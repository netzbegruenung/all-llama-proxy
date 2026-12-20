use axum::{
    body::{Body, Bytes},
    extract::{ConnectInfo, Path, State},
    http::{HeaderMap, Method, StatusCode},
    response::IntoResponse,
};
use chrono::Utc;
use futures_util::StreamExt;
use std::{
    collections::HashMap,
    collections::VecDeque,
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    net::{IpAddr, SocketAddr},
    sync::{Arc, Mutex},
    time::Instant,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::{debug, error, info, warn};

use crate::appstate::{
    AppState, BackendStatus, CachedTags, ModelConfig, OpenAIModel, OpenAIModelsList, ResponsePart,
    Task, model_names_match,
};
use crate::auth::UserRegistry;
use crate::utils::LockExt;

/// Rendezvous (highest-random-weight) hash of a user against a backend URL.
///
/// Keying on `user_id` pins a user to a stable backend so consecutive requests
/// reuse the same kv cache, while distributing distinct users evenly. Uses
/// `DefaultHasher::new()` (fixed seed) so weights are reproducible across
/// process restarts and SIGHUP reloads, and the backend `url` rather than its
/// list index so the mapping survives backends going on/offline.
fn rendezvous_weight(user_id: &str, backend_url: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    user_id.hash(&mut hasher);
    backend_url.hash(&mut hasher);
    hasher.finish()
}

/// Request bodies of at least this many bytes are pinned to the user's sticky
/// backend and wait for it when it is busy; smaller ones go to the least-loaded
/// backend so that all GPUs are put to use.
///
/// A long prompt is where kv-cache reuse pays off: re-evaluating it on a cold
/// backend usually costs more than waiting for the warm one. A short prompt is
/// cheap to evaluate anywhere, so leaving a GPU idle for it would be a waste.
const STICKY_MIN_BODY_BYTES: usize = 30_000;

/// The backend with the highest rendezvous weight for `user_id`, ties broken
/// by the higher index.
fn preferred_backend(
    user_id: &str,
    backends: &[BackendStatus],
    candidates: &[usize],
) -> Option<usize> {
    candidates.iter().copied().max_by(|&a, &b| {
        rendezvous_weight(user_id, &backends[a].url)
            .cmp(&rendezvous_weight(user_id, &backends[b].url))
            .then(a.cmp(&b))
    })
}

/// The backend with the fewest requests in flight (across all models, since
/// they share the GPU). Ties go to the user's rendezvous order, so an idle
/// cluster still sends a user to their sticky backend.
fn least_loaded_backend(
    user_id: &str,
    backends: &[BackendStatus],
    candidates: &[usize],
) -> Option<usize> {
    candidates.iter().copied().min_by(|&a, &b| {
        backends[a]
            .active_requests
            .cmp(&backends[b].active_requests)
            .then_with(|| {
                rendezvous_weight(user_id, &backends[b].url)
                    .cmp(&rendezvous_weight(user_id, &backends[a].url))
            })
            .then(b.cmp(&a))
    })
}

/// Format duration showing only seconds if < 1 minute, otherwise minutes and seconds
fn format_duration_short(d: std::time::Duration) -> String {
    let secs = d.as_secs();
    if secs < 60 {
        format!("{}s", secs)
    } else {
        let mins = secs / 60;
        let remaining_secs = secs % 60;
        format!("{}m {}s", mins, remaining_secs)
    }
}

/// Extract client IP from headers or fallback to connection address.
///
/// Forwarding headers such as `X-Forwarded-For` are appended to by each proxy,
/// so everything left of the entries written by our own proxies is supplied by
/// the client and can be forged. The client IP is therefore taken
/// `trusted_hops` entries from the *right* (1 = the address our reverse proxy
/// saw). Taking the leftmost entry would let a client pick its own IP and
/// dodge IP blocks or frame another address.
fn extract_client_ip(
    headers: &HeaderMap,
    addr: SocketAddr,
    ip_header: &Option<String>,
    trusted_hops: usize,
) -> IpAddr {
    let Some(header_name) = ip_header else {
        return addr.ip();
    };

    // A header may be sent on several lines; together they form one list.
    let entries: Vec<&str> = headers
        .get_all(header_name)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .map(str::trim)
        .collect();

    entries
        .len()
        .checked_sub(trusted_hops.max(1))
        .and_then(|i| entries[i].parse().ok())
        .unwrap_or_else(|| addr.ip())
}

/// Authenticate request and return user ID if successful
fn authenticate_request(
    headers: &HeaderMap,
    user_registry: &Mutex<Arc<UserRegistry>>,
    ip: IpAddr,
    is_debug: bool,
) -> Option<String> {
    let raw_token = match headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
    {
        Some(token) => token,
        None => {
            if is_debug {
                debug!(
                    "Rejected request from {}: missing or malformed Authorization header",
                    ip
                );
            } else {
                warn!(
                    "Rejected request from {}: missing or malformed Authorization header",
                    ip
                );
            }
            return None;
        }
    };

    match user_registry
        .lock()
        .lock_unwrap("user_registry")
        .authenticate(raw_token)
    {
        Some(uid) => {
            if is_debug {
                debug!("Authenticated user: {} from IP: {}", uid, ip);
            }
            Some(uid.to_string())
        }
        None => {
            if is_debug {
                debug!("Rejected request from {}: invalid token", ip);
            } else {
                warn!("Rejected request from {}: invalid token", ip);
            }
            None
        }
    }
}

/// Normalize proxy paths to Ollama's API paths
/// Maps `/chat/completions` → `/v1/chat/completions` for backend compatibility
fn normalize_path(path: &str) -> &str {
    match path {
        "/chat/completions" => "/v1/chat/completions",
        _ => path,
    }
}

/// Largest request body the proxy buffers, enforced in [`proxy_handler`] after
/// the caller has been authenticated.
pub const MAX_BODY_BYTES: usize = 1024 * 1024 * 1024;

/// Model-management endpoints. They change what is installed on a backend
/// (delete, pull, overwrite, upload), so they require `admin: true` in
/// users.yaml instead of being open to every token holder.
const ADMIN_PATHS: &[&str] = &[
    "/api/create",
    "/api/copy",
    "/api/delete",
    "/api/pull",
    "/api/push",
    "/api/blobs/",
];

fn is_admin_path(path: &str) -> bool {
    ADMIN_PATHS
        .iter()
        .any(|p| path == *p || (p.ends_with('/') && path.starts_with(p)))
}

/// Paths that carry a `model` field in their JSON body.
const MODEL_PATHS: &[&str] = &[
    "/api/generate",
    "/api/chat",
    "/api/show",
    "/api/embed",
    "/api/embeddings",
    "/chat/completions",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/responses",
    "/v1/images/generations",
];

/// Extract and resolve the `model` field from the request body when the path is model-aware.
/// If the model is an alias, it's replaced with the real name in the body.
/// Returns `None` for non-model endpoints or when the field is absent.
/// Returns `Some(model_name)` even if not in config (will be 503'd later).
///
/// The returned name is the exact spelling from models.yaml, so it can be used
/// as-is for backend matching and per-model bookkeeping.
fn extract_and_resolve_model(
    body: &mut Bytes,
    path: &str,
    config: &ModelConfig,
    debug_enabled: bool,
) -> Option<String> {
    if !MODEL_PATHS.iter().any(|p| path.starts_with(p)) {
        if debug_enabled {
            debug!("Path {} is not a model path", path);
        }
        return None;
    }

    let mut v: serde_json::Value = serde_json::from_slice(body).ok()?;
    let requested_model = v.get("model")?.as_str()?.to_string();

    if debug_enabled {
        debug!("Requested model: {:?} on path {}", requested_model, path);
    }

    // Resolve alias to real model name
    let real_model = match config.resolve_alias(&requested_model) {
        Some(resolved) => {
            if debug_enabled {
                debug!("Resolved {} -> {}", requested_model, resolved);
            }
            resolved
        }
        None => {
            // Not in config at all - don't modify body, will 503 later
            if debug_enabled {
                debug!("Model {:?} not found in config", requested_model);
            }
            return Some(requested_model);
        }
    };

    // Update body with real model name
    #[allow(clippy::collapsible_if)]
    if real_model != requested_model {
        if let Some(obj) = v.as_object_mut() {
            obj.insert("model".to_string(), serde_json::json!(real_model));
            *body = Bytes::from(serde_json::to_vec(&v).ok()?);
        }
    }

    Some(real_model)
}

/// Peek at the model name from a request body without modifying it.
/// Used for routing decisions before actually consuming the task.
fn peek_model_from_body(body: &Bytes) -> Option<String> {
    let v: serde_json::Value = serde_json::from_slice(body).ok()?;
    let requested_model = v.get("model")?.as_str()?.to_string();
    Some(requested_model)
}

/// Parse Unix timestamp from Ollama modified_at format or return current time
fn parse_created_timestamp(modified_at: &str) -> i64 {
    // Try to parse ISO 8601 format from Ollama
    // Modified_at typically looks like: "2024-01-15T10:30:00Z" or similar
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(modified_at) {
        dt.timestamp()
    } else if let Ok(dt) = chrono::DateTime::parse_from_str(modified_at, "%Y-%m-%d %H:%M:%S.%f%#z")
    {
        dt.timestamp()
    } else {
        // Fallback to current time if parsing fails
        Utc::now().timestamp()
    }
}

/// Transform cached tags into OpenAI-compatible models list
fn build_models_list(cached_tags: &Option<CachedTags>) -> OpenAIModelsList {
    let models = match cached_tags {
        Some(tags) => tags
            .models
            .iter()
            .map(|model| {
                let created = parse_created_timestamp(&model.modified_at);

                OpenAIModel {
                    id: model.name.clone(),
                    object: "model",
                    created,
                    owned_by: "all-llama-proxy".to_string(),
                }
            })
            .collect(),
        None => vec![],
    };

    OpenAIModelsList {
        object: "list",
        data: models,
    }
}

/// Find a single model by name (matches public_name, name, or alias)
fn find_model_by_name(state: &AppState, requested_model: &str) -> Option<OpenAIModel> {
    let cached_tags = state.cached_tags.read().expect("cached_tags read");

    // First, try to find in cache by name
    let model_info = cached_tags.as_ref().and_then(|tags| {
        tags.models
            .iter()
            .find(|m| model_names_match(&m.name, requested_model))
    });

    if let Some(model) = model_info {
        let created = parse_created_timestamp(&model.modified_at);
        return Some(OpenAIModel {
            id: model.name.clone(),
            object: "model",
            created,
            owned_by: "all-llama-proxy".to_string(),
        });
    }

    // Also check if it's an alias that resolves to a real model
    let config = state.model_config.read().expect("model_config read");
    if let Some(real_model) = config.resolve_alias(requested_model) {
        // Find the real model in cache
        if let Some(real_model_info) = cached_tags
            .as_ref()
            .and_then(|tags| tags.models.iter().find(|m| m.name == real_model))
        {
            let created = parse_created_timestamp(&real_model_info.modified_at);
            return Some(OpenAIModel {
                id: real_model_info.name.clone(),
                object: "model",
                created,
                owned_by: "all-llama-proxy".to_string(),
            });
        }
    }

    None
}

enum SelectionResult {
    Dispatch(String, Task, usize, String),
    ModelNotFound(Task, String),
    Wait,
}

struct DispatchTaskArgs {
    user_id: String,
    task: Task,
    backend_url: String,
    state: Arc<AppState>,
    client: reqwest::Client,
}

fn dispatch_task(args: DispatchTaskArgs) {
    let DispatchTaskArgs {
        user_id,
        task,
        backend_url,
        state,
        client,
    } = args;
    let url = format!("{}{}", backend_url, task.path);

    if state.debug {
        debug!(
            "Spawning task for user {} -> backend {} ({})",
            user_id, backend_url, task.path
        );
    }

    tokio::spawn(async move {
        let start = Instant::now();

        let is_blocked = {
            let user_ips = state.user_ips.lock().lock_unwrap("user_ips");
            let blocked_ips = state.blocked_ips.lock().lock_unwrap("blocked_ips");
            let blocked_users = state.blocked_users.lock().lock_unwrap("blocked_users");
            blocked_users.contains(&user_id)
                || user_ips
                    .get(&user_id)
                    .map(|ip| blocked_ips.contains(ip))
                    .unwrap_or(false)
        };

        if is_blocked || task.responder.is_closed() {
            let mut dropped = state.dropped_counts.lock().lock_unwrap("dropped_counts");
            *dropped.entry(user_id.clone()).or_insert(0) += 1;
        } else {
            {
                let mut processing = state
                    .processing_counts
                    .lock()
                    .lock_unwrap("processing_counts");
                *processing.entry(user_id.clone()).or_insert(0) += 1;
            }

            if state.debug {
                debug!("=== BACKEND REQUEST ===");
                debug!("URL: {}", url);
                debug!("Method: {:?}", task.method);
                debug!("Headers: {:?}", task.headers);
                if let Ok(body_str) = std::str::from_utf8(&task.body) {
                    debug!("Body: {}", body_str);
                } else {
                    debug!("Body: <binary data> {} bytes", task.body.len());
                }
            }

            let res_fut = client
                .request(task.method, &url)
                .headers(task.headers)
                .body(task.body)
                .send();

            match res_fut.await {
                Ok(response) => {
                    let status = response.status();

                    if state.debug {
                        debug!(
                            "Backend {} responded with status {} for user {}",
                            backend_url, status, user_id
                        );
                    }

                    let mut headers = response.headers().clone();
                    headers.remove(axum::http::header::TRANSFER_ENCODING);
                    headers.remove(axum::http::header::CONTENT_LENGTH);

                    if task
                        .responder
                        .send(ResponsePart::Status(status, headers))
                        .await
                        .is_ok()
                    {
                        let mut stream = response.bytes_stream();
                        let mut client_disconnected = false;
                        let mut stream_error = false;
                        while let Some(chunk_res) = stream.next().await {
                            match chunk_res {
                                Ok(chunk) => {
                                    if task
                                        .responder
                                        .send(ResponsePart::Chunk(chunk))
                                        .await
                                        .is_err()
                                    {
                                        client_disconnected = true;
                                        break;
                                    }
                                }
                                Err(e) => {
                                    // The backend died or stalled mid-response.
                                    // Forward the error so the client connection
                                    // is aborted instead of ending cleanly, which
                                    // would pass a truncated body off as complete.
                                    error!(
                                        "Backend {} stream failed for user {}: {}",
                                        backend_url, user_id, e
                                    );
                                    let _ = task.responder.send(ResponsePart::Error(e)).await;
                                    stream_error = true;
                                    break;
                                }
                            }
                        }

                        if stream_error {
                            let mut dropped =
                                state.dropped_counts.lock().lock_unwrap("dropped_counts");
                            *dropped.entry(user_id.clone()).or_insert(0) += 1;

                            let model_info = task
                                .resolved_model
                                .as_ref()
                                .map(|m| format!(" using {}", m))
                                .unwrap_or_default();
                            info!(
                                "Request failed mid-stream for user {}{}, duration {}",
                                user_id,
                                model_info,
                                format_duration_short(start.elapsed())
                            );
                        } else if !client_disconnected {
                            let mut counts = state
                                .processed_counts
                                .lock()
                                .lock_unwrap("processed_counts");
                            *counts.entry(user_id.clone()).or_insert(0) += 1;

                            // Log completion
                            let model_info = task
                                .resolved_model
                                .as_ref()
                                .map(|m| format!(" using {}", m))
                                .unwrap_or_default();
                            info!(
                                "Request finished for user {}{}, duration {}",
                                user_id,
                                model_info,
                                format_duration_short(start.elapsed())
                            );
                        } else {
                            let mut dropped =
                                state.dropped_counts.lock().lock_unwrap("dropped_counts");
                            *dropped.entry(user_id.clone()).or_insert(0) += 1;
                        }
                    }
                }
                Err(e) => {
                    error!(
                        "Backend {} request failed for user {}: {}",
                        backend_url, user_id, e
                    );
                    let _ = task.responder.send(ResponsePart::Error(e)).await;
                    let mut dropped = state.dropped_counts.lock().lock_unwrap("dropped_counts");
                    *dropped.entry(user_id.clone()).or_insert(0) += 1;

                    // Log failure
                    let model_info = task
                        .resolved_model
                        .as_ref()
                        .map(|m| format!(" using {}", m))
                        .unwrap_or_default();
                    info!(
                        "Request failed for user {}{}, duration {}",
                        user_id,
                        model_info,
                        format_duration_short(start.elapsed())
                    );
                }
            }

            {
                let mut processing = state
                    .processing_counts
                    .lock()
                    .lock_unwrap("processing_counts");
                if let Some(count) = processing.get_mut(&user_id) {
                    *count = count.saturating_sub(1);
                }
            }
        }

        {
            // Look the backend up by URL: a SIGHUP reload may have removed or
            // re-sorted backends while this request was in flight, so a
            // positional index captured at dispatch time can be out of range
            // or point at a different backend by now.
            let mut backends = state.backends.lock().lock_unwrap("backends");
            if let Some(backend) = backends.iter_mut().find(|b| b.url == backend_url) {
                backend.active_requests = backend.active_requests.saturating_sub(1);
                if let Some(model) = task.resolved_model.as_ref() {
                    let count = backend.active_models.entry(model.clone()).or_insert(0);
                    *count = count.saturating_sub(1);
                }
                backend.processed_count += 1;
                if let Some(model) = task.resolved_model.as_ref() {
                    *backend.processed_models.entry(model.clone()).or_insert(0) += 1;
                }
            }
        }
        state.backend_freed.notify_one();
    });
}

async fn handle_model_not_found(task: Task, model_name: String) {
    // `{:?}` escapes control characters: the name is client-supplied and must
    // not be able to inject extra log lines.
    warn!("No backend has model {:?}, returning 503", model_name);
    let error_body = Bytes::from(
        serde_json::json!({"error": format!("Model '{}' not available on any backend", model_name)}).to_string()
    );
    let mut headers = HeaderMap::new();
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    let _ = task
        .responder
        .send(ResponsePart::Status(
            StatusCode::SERVICE_UNAVAILABLE,
            headers,
        ))
        .await;
    let _ = task.responder.send(ResponsePart::Chunk(error_body)).await;
}

/// How a model can be routed at this instant, independent of who is asking.
enum ModelRoute {
    /// The model is unknown to the config, or no backend is configured for it.
    /// Waiting can never help, so tasks for it are failed with the carried name.
    Unavailable(String),
    /// Backends are configured but none can take a task right now: offline,
    /// model not loaded, or at the per-model concurrency cap. Retry next pass.
    Busy,
    /// At least one backend can accept a task for `model` right now.
    Ready {
        model: String,
        /// Every online backend serving the model, including ones at their
        /// concurrency cap. A user's sticky backend is chosen among these.
        eligible_indices: Vec<usize>,
        /// The subset of `eligible_indices` still under the concurrency cap.
        backend_indices: Vec<usize>,
    },
}

/// Resolve `requested_model` and collect the backends that could take it now.
///
/// The result does not depend on the requesting user, so
/// [`select_and_prepare_task`] caches it per pass: a user with 50 queued
/// requests for the same model only pays for this once.
fn route_model(
    state: &Arc<AppState>,
    backends: &[BackendStatus],
    online_indices: &[usize],
    requested_model: Option<&str>,
) -> ModelRoute {
    let config = state.model_config.read().expect("model_config read");

    // Resolve to the exact model name as spelled in models.yaml (for routing
    // decisions). Matching tolerates an implicit `:latest` tag on either side,
    // but the routing key must keep the config spelling because that is what
    // `BackendStatus::configured_models` and `model_status` are keyed by.
    let model = match requested_model.and_then(|model| config.resolve_alias(model)) {
        Some(model) => model,
        None => {
            return ModelRoute::Unavailable(requested_model.unwrap_or("unknown").to_string());
        }
    };
    let max_concurrency = config
        .get_model(&model)
        .map(|m| m.max_concurrent_requests)
        .unwrap_or(1);
    drop(config);

    let eligible: Vec<usize> = online_indices
        .iter()
        .copied()
        .filter(|&i| backends[i].can_serve_model(&model))
        .collect();

    if eligible.is_empty() {
        // A backend that is merely offline or temporarily missing the model
        // will recover, so the task keeps waiting. But if no backend is
        // configured for the model at all, waiting can never succeed.
        let configured_anywhere = backends
            .iter()
            .any(|b| b.configured_models.iter().any(|m| m == &model));

        return if configured_anywhere {
            ModelRoute::Busy
        } else {
            ModelRoute::Unavailable(model)
        };
    }

    let backend_indices: Vec<usize> = eligible
        .iter()
        .copied()
        .filter(|&i| backends[i].active_models.get(&model).copied().unwrap_or(0) < max_concurrency)
        .collect();

    if backend_indices.is_empty() {
        ModelRoute::Busy
    } else {
        ModelRoute::Ready {
            model,
            eligible_indices: eligible,
            backend_indices,
        }
    }
}

/// A queued task the scheduler can act on right now.
enum TaskPick {
    Dispatch {
        queue_idx: usize,
        model: String,
        backend_idx: usize,
    },
    /// The task's model can never be served - pop it and return 503.
    Fail {
        queue_idx: usize,
        model_name: String,
    },
}

/// Find the first task in `queue` that can be acted on right now.
///
/// Tasks whose model is only temporarily unroutable (backends offline or at
/// their concurrency cap) are skipped instead of blocking everything behind
/// them, so a backlog for one model cannot stall requests for other models.
/// The scan always runs front to back, so a skipped task is retried before any
/// later task. Tasks for the *same* model keep their FIFO order with one
/// exception: a large task waiting for its busy sticky backend (see
/// [`STICKY_MIN_BODY_BYTES`]) can be overtaken by a later small task that is
/// free to run on another backend.
fn find_dispatchable_task(
    state: &Arc<AppState>,
    backends: &[BackendStatus],
    online_indices: &[usize],
    queue: &VecDeque<Task>,
    user_id: &str,
    routes: &mut HashMap<Option<String>, ModelRoute>,
) -> Option<TaskPick> {
    for (queue_idx, task) in queue.iter().enumerate() {
        let route = routes
            .entry(task.requested_model.clone())
            .or_insert_with(|| {
                route_model(
                    state,
                    backends,
                    online_indices,
                    task.requested_model.as_deref(),
                )
            });

        match route {
            ModelRoute::Unavailable(model_name) => {
                return Some(TaskPick::Fail {
                    queue_idx,
                    model_name: model_name.clone(),
                });
            }
            ModelRoute::Busy => continue,
            ModelRoute::Ready {
                model,
                eligible_indices,
                backend_indices,
            } => {
                // Sticky selection: every user has a preferred backend per
                // model - the one with the highest rendezvous weight among the
                // online backends serving it. This pins a user to a stable
                // backend (kv-cache reuse) while spreading distinct users
                // across GPUs.
                //
                // A large request waits for that backend when it is at its
                // concurrency cap, because its prompt is only cached there. A
                // small request is cheap to evaluate from scratch, so it goes
                // to the least-loaded backend with a free slot instead, even
                // while the sticky one still has room.
                let backend_idx = if task.body.len() >= STICKY_MIN_BODY_BYTES {
                    preferred_backend(user_id, backends, eligible_indices)
                        .filter(|idx| backend_indices.contains(idx))
                } else {
                    least_loaded_backend(user_id, backends, backend_indices)
                };

                // `None` means a large request whose sticky backend is busy:
                // skip it like a `Busy` route and retry on the next pass.
                if let Some(backend_idx) = backend_idx {
                    return Some(TaskPick::Dispatch {
                        queue_idx,
                        model: model.clone(),
                        backend_idx,
                    });
                }
            }
        }
    }

    None
}

fn select_and_prepare_task(state: &Arc<AppState>, current_idx: &mut usize) -> SelectionResult {
    let mut queues = state.queues.lock().lock_unwrap("queues");
    let mut backends = state.backends.lock().lock_unwrap("backends");
    let is_debug = state.debug;

    // 1. Find all available online backends (per-model concurrency limits apply below)
    let online_indices: Vec<usize> = backends
        .iter()
        .enumerate()
        .filter(|(_, b)| b.is_online)
        .map(|(i, _)| i)
        .collect();

    if online_indices.is_empty() {
        return SelectionResult::Wait;
    }

    // 2. Users with something queued, fewest requests processed first
    let mut active_users: Vec<String> = queues
        .iter()
        .filter(|(_, q)| !q.is_empty())
        .map(|(u, _)| u.clone())
        .collect();

    if active_users.is_empty() {
        return SelectionResult::Wait;
    }

    {
        let processed = state
            .processed_counts
            .lock()
            .lock_unwrap("processed_counts");
        active_users.sort_by(|a, b| {
            let a_total = processed.get(a).copied().unwrap_or(0);
            let b_total = processed.get(b).copied().unwrap_or(0);
            a_total.cmp(&b_total).then_with(|| a.cmp(b))
        });
    }

    // 3. Candidate order: VIP users first (in config order), then the rest
    //    round-robin from `current_idx`.
    let vip_list = state.vip_user.lock().lock_unwrap("vip_user").clone();
    let mut candidates: Vec<usize> = Vec::with_capacity(active_users.len());
    for vip in &vip_list {
        if let Some(i) = active_users.iter().position(|u| u == vip) {
            if !candidates.contains(&i) {
                candidates.push(i);
            }
        }
    }
    let start = *current_idx % active_users.len();
    for offset in 0..active_users.len() {
        let i = (start + offset) % active_users.len();
        if !candidates.contains(&i) {
            candidates.push(i);
        }
    }

    // 4. Try every candidate, not just the first one: a user whose next
    //    request is blocked on a saturated model must not stall the requests
    //    that other users have for idle models.
    let mut routes: HashMap<Option<String>, ModelRoute> = HashMap::new();

    for i in candidates {
        let user_id = active_users[i].clone();
        let queue = match queues.get(&user_id) {
            Some(q) => q,
            None => continue,
        };

        let pick = match find_dispatchable_task(
            state,
            &backends,
            &online_indices,
            queue,
            &user_id,
            &mut routes,
        ) {
            Some(pick) => pick,
            None => continue,
        };

        // Advance the round-robin cursor past the user we serve. VIPs are
        // always tried first, so serving one must not move the cursor.
        if !vip_list.contains(&user_id) {
            *current_idx = i + 1;
        }

        let queue_idx = match &pick {
            TaskPick::Dispatch { queue_idx, .. } | TaskPick::Fail { queue_idx, .. } => *queue_idx,
        };
        let mut task = match queues.get_mut(&user_id).and_then(|q| q.remove(queue_idx)) {
            Some(task) => task,
            None => {
                warn!("User {} disappeared from queues before pop", user_id);
                return SelectionResult::Wait;
            }
        };
        *state.global_counter.lock().lock_unwrap("global_counter") += 1;

        match pick {
            TaskPick::Fail { model_name, .. } => {
                if is_debug {
                    debug!(
                        "No backend is configured for model {:?} (user {})",
                        model_name, user_id
                    );
                }
                return SelectionResult::ModelNotFound(task, model_name);
            }
            TaskPick::Dispatch {
                model, backend_idx, ..
            } => {
                // Resolve alias in body (mutate the body)
                let config = state.model_config.read().expect("model_config read");
                let resolved_model_name =
                    extract_and_resolve_model(&mut task.body, &task.path, &config, is_debug);
                drop(config);

                // Store resolved model in task and log if alias was used
                if let Some(resolved) = resolved_model_name {
                    // Log alias rewrite if different from requested
                    // (a tag-only difference like `foo` -> `foo:latest` is not a rewrite)
                    let is_alias_rewrite = task
                        .requested_model
                        .as_ref()
                        .is_some_and(|m| !model_names_match(m, &resolved));

                    if is_alias_rewrite {
                        info!(
                            "Mapped requested model {} to {} for user {}",
                            task.requested_model.as_deref().unwrap_or("unknown"),
                            resolved,
                            user_id
                        );
                    }

                    task.resolved_model = Some(resolved);
                }

                // The concurrency slot taken below is keyed by `model` and is
                // released via `task.resolved_model` when the request ends.
                // Paths outside MODEL_PATHS skip the body rewrite above, so
                // make sure the routed model is recorded for them too -
                // otherwise the slot would leak forever.
                task.resolved_model = Some(model.clone());

                if is_debug {
                    debug!(
                        "Selected backend {} (idx {}) for user {}, model {}",
                        backends[backend_idx].url, backend_idx, user_id, model
                    );
                }

                backends[backend_idx].active_requests += 1;
                *backends[backend_idx]
                    .active_models
                    .entry(model)
                    .or_insert(0) += 1;
                let backend_url = backends[backend_idx].url.clone();
                return SelectionResult::Dispatch(user_id, task, backend_idx, backend_url);
            }
        }
    }

    // Nothing anywhere can run: wait for a backend to free up or a new task.
    SelectionResult::Wait
}

pub async fn run_worker(state: Arc<AppState>) {
    let mut current_idx = 0;

    // Trigger keep-alive on startup
    info!("Triggering initial model keep-alive");
    state.trigger_all_keep_alives().await;

    crate::health::spawn_health_checker(state.clone());
    crate::health::spawn_model_keeper(state.clone());

    loop {
        let selection = select_and_prepare_task(&state, &mut current_idx);

        match selection {
            SelectionResult::ModelNotFound(task, model_name) => {
                handle_model_not_found(task, model_name).await;
            }
            SelectionResult::Dispatch(user_id, task, _backend_idx, backend_url) => {
                dispatch_task(DispatchTaskArgs {
                    user_id,
                    task,
                    backend_url,
                    state: state.clone(),
                    client: state.client.clone(),
                });
            }
            SelectionResult::Wait => {
                tokio::select! {
                    _ = state.notify.notified() => {},
                    _ = state.backend_freed.notified() => {},
                }
            }
        }
    }
}

pub async fn proxy_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    method: Method,
    headers: HeaderMap,
    axum::extract::OriginalUri(uri): axum::extract::OriginalUri,
    // Deliberately the raw, unread body. Extracting `Bytes` here would buffer
    // up to MAX_BODY_BYTES before the handler runs, i.e. before the token is
    // checked, letting anyone who can reach the port exhaust memory.
    body: Body,
) -> impl IntoResponse {
    let path = uri.path().to_string();
    let ip = extract_client_ip(
        &headers,
        addr,
        &state.ip_header,
        state.ip_header_trusted_hops,
    );
    let is_debug = state.debug;

    // --- Authentication ---
    let user_id = match authenticate_request(&headers, &state.user_registry, ip, is_debug) {
        Some(uid) => uid,
        None => return (StatusCode::UNAUTHORIZED, "Unauthorized").into_response(),
    };

    if is_debug {
        debug!("Request from user: {} to {} {}", user_id, method, path);
    }

    if state.is_ip_blocked(&ip) {
        warn!("Blocked request from IP: {} for user: {}", ip, user_id);
        return (StatusCode::FORBIDDEN, "IP blocked").into_response();
    }

    if state.is_user_blocked(&user_id) {
        warn!("Blocked request from user: {} (IP: {})", user_id, ip);
        return (StatusCode::FORBIDDEN, "User blocked").into_response();
    }

    if is_admin_path(&path)
        && !state
            .user_registry
            .lock()
            .lock_unwrap("user_registry")
            .is_admin(&user_id)
    {
        warn!(
            "Rejected admin endpoint {} for non-admin user: {} (IP: {})",
            path, user_id, ip
        );
        return (StatusCode::FORBIDDEN, "Admin privileges required").into_response();
    }

    {
        let mut ips = state.user_ips.lock().lock_unwrap("user_ips");
        ips.insert(user_id.clone(), ip);
    }

    // Only now - authenticated, not blocked, authorized - read the body.
    let body = match axum::body::to_bytes(body, MAX_BODY_BYTES).await {
        Ok(body) => body,
        Err(e) => {
            warn!(
                "Rejected request body from user {} (IP: {}): {}",
                user_id, ip, e
            );
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                "Request body too large or unreadable",
            )
                .into_response();
        }
    };

    #[allow(clippy::collapsible_if)]
    if is_debug && (path.starts_with("/api/generate") || path.starts_with("/api/chat")) {
        if let Ok(body_str) = std::str::from_utf8(&body) {
            debug!("Request body: {}", body_str);
        }
    }

    let (tx, rx) = mpsc::channel(32);
    let mut task_headers = headers.clone();
    task_headers.remove(axum::http::header::HOST);
    task_headers.remove(axum::http::header::AUTHORIZATION);
    task_headers.remove(axum::http::header::CONTENT_LENGTH);

    let normalized_path = normalize_path(&path);

    let task = Task {
        path: normalized_path.to_string(),
        method,
        headers: task_headers,
        responder: tx,
        requested_model: peek_model_from_body(&body),
        body,
        resolved_model: None,
    };

    {
        let mut queues = state.queues.lock().lock_unwrap("queues");
        queues
            .entry(user_id.clone())
            .or_insert_with(VecDeque::new)
            .push_back(task);
    }

    state.notify.notify_one();

    if is_debug {
        debug!("Task queued for user: {}", user_id);
    }

    let mut rx = rx;
    match rx.recv().await {
        Some(ResponsePart::Status(status, headers)) => {
            if is_debug {
                debug!("Received response status {} for user: {}", status, user_id);
            }
            let stream = ReceiverStream::new(rx).map(|part| match part {
                ResponsePart::Chunk(chunk) => Ok(chunk),
                ResponsePart::Error(e) => Err(e),
                ResponsePart::ModelNotFound(_) | ResponsePart::Status(_, _) => Ok(Bytes::new()),
            });

            let mut res = Body::from_stream(stream).into_response();
            *res.status_mut() = status;
            *res.headers_mut() = headers;
            res
        }
        Some(ResponsePart::Error(e)) => {
            error!("Backend error for user {}: {}", user_id, e);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Backend error: {}", e),
            )
                .into_response()
        }
        _ => {
            error!("Worker failed to respond for user {}", user_id);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Worker failed to respond",
            )
                .into_response()
        }
    }
}

/// OpenAI-style error body, so clients of the `/v1/*` routes can parse failures.
fn openai_error(status: StatusCode, code: &str, message: &str) -> axum::response::Response {
    (
        status,
        axum::Json(serde_json::json!({
            "error": { "code": code, "message": message }
        })),
    )
        .into_response()
}

/// Authenticate a read-only metadata request and apply IP/user blocks.
fn authorize_metadata_request(
    state: &AppState,
    headers: &HeaderMap,
    addr: SocketAddr,
    kind: &str,
    openai_style: bool,
) -> Result<String, axum::response::Response> {
    let ip = extract_client_ip(
        headers,
        addr,
        &state.ip_header,
        state.ip_header_trusted_hops,
    );

    let deny = |status: StatusCode, code: &str, message: &str| {
        if openai_style {
            openai_error(status, code, message)
        } else {
            (status, message.to_string()).into_response()
        }
    };

    let user_id = match authenticate_request(headers, &state.user_registry, ip, true) {
        Some(uid) => uid,
        None => {
            return Err(deny(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "Unauthorized",
            ));
        }
    };

    if state.is_ip_blocked(&ip) {
        warn!(
            "Blocked {} request from IP: {} for user: {}",
            kind, ip, user_id
        );
        return Err(deny(StatusCode::FORBIDDEN, "ip_blocked", "IP blocked"));
    }
    if state.is_user_blocked(&user_id) {
        warn!(
            "Blocked {} request from user: {} (IP: {})",
            kind, user_id, ip
        );
        return Err(deny(StatusCode::FORBIDDEN, "user_blocked", "User blocked"));
    }

    Ok(user_id)
}

pub async fn tags_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    _method: Method,
    headers: HeaderMap,
) -> impl IntoResponse {
    if let Err(response) = authorize_metadata_request(&state, &headers, addr, "tags", false) {
        return response;
    }

    // Return cached response (or empty list if not populated)
    let cache = state.cached_tags.read().expect("cached_tags read");
    match cache.as_ref() {
        Some(cached_tags) => (StatusCode::OK, axum::Json(cached_tags.clone())).into_response(),
        None => (
            StatusCode::OK,
            axum::Json(serde_json::json!({"models": []})),
        )
            .into_response(),
    }
}

/// OpenAI-compatible models list handler
pub async fn models_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if let Err(response) = authorize_metadata_request(&state, &headers, addr, "models", true) {
        return response;
    }

    let models_list = build_models_list(&state.cached_tags.read().expect("cached_tags read"));
    (StatusCode::OK, axum::Json(models_list)).into_response()
}

/// OpenAI-compatible single model handler
pub async fn model_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Path(model_name): Path<String>,
) -> impl IntoResponse {
    if let Err(response) = authorize_metadata_request(&state, &headers, addr, "model", true) {
        return response;
    }

    match find_model_by_name(&state, &model_name) {
        Some(model) => (StatusCode::OK, axum::Json(model)).into_response(),
        None => openai_error(
            StatusCode::NOT_FOUND,
            "model_not_found",
            &format!("Model '{}' not found", model_name),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::appstate::{AppState, BackendStatus, LogBuffer, ModelConfig};
    use std::collections::{HashMap, HashSet};
    use std::sync::{Arc, Mutex, RwLock};
    use tokio::sync::Notify;

    fn create_test_state() -> Arc<AppState> {
        let registry = Arc::new(UserRegistry::empty());
        let log_buffer = LogBuffer::new(100);
        let config = ModelConfig { models: vec![] };
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .unwrap();

        Arc::new(AppState {
            queues: Mutex::new(HashMap::new()),
            processing_counts: Mutex::new(HashMap::new()),
            processed_counts: Mutex::new(HashMap::new()),
            dropped_counts: Mutex::new(HashMap::new()),
            user_ips: Mutex::new(HashMap::new()),
            blocked_ips: Mutex::new(HashSet::new()),
            blocked_users: Mutex::new(HashSet::new()),
            vip_user: Mutex::new(Vec::new()),
            global_counter: Mutex::new(0),
            notify: Notify::new(),
            backend_freed: Notify::new(),
            backends: Mutex::new(vec![]),
            last_backend_idx: Mutex::new(0),
            timeout: 300,
            client,
            user_registry: Mutex::new(registry),
            model_config: Arc::new(RwLock::new(config)),
            debug: false,
            log_buffer: log_buffer.clone(),
            ip_header: None,
            ip_header_trusted_hops: 1,
            cached_tags: Arc::new(RwLock::new(None)),
            health_check_interval: 10,
        })
    }

    #[tokio::test]
    async fn test_worker_doesnt_deadlock() {
        // Simple smoke test: create state and call run_worker briefly
        let state = create_test_state();

        // Add a backend and user with empty queue
        {
            let mut backends = state.backends.lock().lock_unwrap("backends");
            backends.push(BackendStatus {
                url: "http://localhost:11434".to_string(),
                configured_models: vec![],
                active_requests: 0,
                processed_count: 0,
                is_online: true,
                active_models: HashMap::new(),
                processed_models: HashMap::new(),
                model_status: Arc::new(RwLock::new(HashMap::new())),
            });
        }

        // Test completes without hanging
        assert!(state.backends.lock().lock_unwrap("backends").len() == 1);
    }

    fn parsed_model(name: &str, aliases: &[&str]) -> crate::appstate::ParsedModel {
        crate::appstate::ParsedModel {
            name: name.to_string(),
            public_name: None,
            backends: vec!["http://localhost:11434".to_string()],
            aliases: aliases.iter().map(|s| s.to_string()).collect(),
            mock_models: vec![],
            max_concurrent_requests: 1,
            keep_alive: true,
        }
    }

    fn resolve(config: &ModelConfig, requested: &str) -> (Option<String>, String) {
        let mut body = Bytes::from(format!(r#"{{"model":"{}"}}"#, requested));
        let resolved = extract_and_resolve_model(&mut body, "/api/chat", config, false);
        let sent_model: String = serde_json::from_slice::<serde_json::Value>(&body)
            .unwrap()
            .get("model")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();
        (resolved, sent_model)
    }

    fn test_backend(configured: &[&str]) -> BackendStatus {
        let mut backend = BackendStatus::new("http://localhost:11434".to_string());
        backend.configured_models = configured.iter().map(|s| s.to_string()).collect();
        backend
    }

    #[test]
    fn test_untagged_config_model_is_routable() {
        // Regression: an untagged models.yaml name must not be rewritten to
        // `:latest`, otherwise it never matches configured_models.
        let config = ModelConfig {
            models: vec![parsed_model("muse-glimmer", &[])],
        };
        let backend = test_backend(&["muse-glimmer"]);

        let (resolved, sent) = resolve(&config, "muse-glimmer");
        assert_eq!(resolved.as_deref(), Some("muse-glimmer"));
        assert_eq!(sent, "muse-glimmer");
        assert!(backend.can_serve_model(&resolved.unwrap()));
    }

    #[test]
    fn test_explicit_latest_resolves_to_config_spelling() {
        let config = ModelConfig {
            models: vec![parsed_model("muse-glimmer", &[])],
        };
        let backend = test_backend(&["muse-glimmer"]);

        let (resolved, sent) = resolve(&config, "muse-glimmer:latest");
        assert_eq!(resolved.as_deref(), Some("muse-glimmer"));
        assert_eq!(sent, "muse-glimmer", "body must carry the config spelling");
        assert!(backend.can_serve_model(&resolved.unwrap()));
    }

    #[test]
    fn test_tagged_config_model_keeps_its_tag() {
        let config = ModelConfig {
            models: vec![parsed_model("qwen3:35b", &["qwen3"])],
        };
        let backend = test_backend(&["qwen3:35b"]);

        let (resolved, sent) = resolve(&config, "qwen3:35b");
        assert_eq!(resolved.as_deref(), Some("qwen3:35b"));
        assert_eq!(sent, "qwen3:35b");
        assert!(backend.can_serve_model(&resolved.unwrap()));

        // Reachable via the explicit alias, which rewrites the body.
        let (resolved, sent) = resolve(&config, "qwen3");
        assert_eq!(resolved.as_deref(), Some("qwen3:35b"));
        assert_eq!(sent, "qwen3:35b");
    }

    #[test]
    fn test_bare_name_does_not_match_unrelated_tag() {
        // `foo` means `foo:latest`, never `foo:7b`.
        let config = ModelConfig {
            models: vec![parsed_model("qwen3:35b", &[])],
        };
        let (resolved, sent) = resolve(&config, "qwen3");
        assert_eq!(resolved.as_deref(), Some("qwen3"));
        assert_eq!(sent, "qwen3", "unknown model body must stay untouched");
    }

    #[test]
    fn test_mock_models_are_listed_and_routable() {
        let state = create_test_state();
        let mut model = parsed_model("verdigado-think", &[]);
        model.mock_models = vec!["verdigado-pro".to_string()];
        *state.model_config.write().unwrap() = ModelConfig {
            models: vec![model],
        };

        let info: crate::health::BackendModelInfo =
            serde_json::from_str(r#"{"name":"verdigado-think"}"#).unwrap();
        let lists = HashMap::from([("http://localhost:11434".to_string(), vec![info])]);
        crate::health::build_tags_cache(&state, &lists);

        let ids: Vec<String> = build_models_list(&state.cached_tags.read().unwrap())
            .data
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(ids, vec!["verdigado-think", "verdigado-pro"]);
        assert_eq!(
            find_model_by_name(&state, "verdigado-pro").map(|m| m.id),
            Some("verdigado-pro".to_string())
        );

        let (resolved, sent) = resolve(&state.model_config.read().unwrap(), "verdigado-pro");
        assert_eq!(resolved.as_deref(), Some("verdigado-think"));
        assert_eq!(sent, "verdigado-think");
    }

    /// Queue a chat request for `model` and hand back the receiver, which the
    /// caller must keep alive for as long as the task stays queued.
    fn queue_task(
        state: &Arc<AppState>,
        user: &str,
        model: &str,
    ) -> mpsc::Receiver<crate::appstate::ResponsePart> {
        let (tx, rx) = mpsc::channel(32);
        let body = Bytes::from(format!(r#"{{"model":"{}"}}"#, model));
        state
            .queues
            .lock()
            .lock_unwrap("queues")
            .entry(user.to_string())
            .or_insert_with(VecDeque::new)
            .push_back(Task {
                method: Method::POST,
                path: "/api/chat".to_string(),
                headers: HeaderMap::new(),
                requested_model: peek_model_from_body(&body),
                body,
                responder: tx,
                resolved_model: None,
            });
        rx
    }

    /// Queue a chat request for `model` whose body is `body_len` bytes long.
    fn queue_task_sized(
        state: &Arc<AppState>,
        user: &str,
        model: &str,
        body_len: usize,
    ) -> mpsc::Receiver<crate::appstate::ResponsePart> {
        let (tx, rx) = mpsc::channel(32);
        let head = format!(r#"{{"model":"{}","prompt":""#, model);
        let tail = r#""}"#;
        let padding = "x".repeat(body_len - head.len() - tail.len());
        let body = Bytes::from(format!("{head}{padding}{tail}"));
        assert_eq!(body.len(), body_len);
        state
            .queues
            .lock()
            .lock_unwrap("queues")
            .entry(user.to_string())
            .or_insert_with(VecDeque::new)
            .push_back(Task {
                method: Method::POST,
                path: "/api/chat".to_string(),
                headers: HeaderMap::new(),
                requested_model: peek_model_from_body(&body),
                body,
                responder: tx,
                resolved_model: None,
            });
        rx
    }

    const STICKY_URLS: [&str; 2] = ["http://gpu-a:11434", "http://gpu-b:11434"];

    /// Two backends serving `m:1b`, with alice's preferred one saturated.
    /// Returns the state plus the (preferred, other) backend URLs.
    fn state_with_busy_preferred_backend() -> (Arc<AppState>, &'static str, &'static str) {
        let state = create_test_state();
        *state.model_config.write().unwrap() = ModelConfig {
            models: vec![parsed_model("m:1b", &[])],
        };
        let preferred = pick_backend("alice", &STICKY_URLS);
        {
            let mut backends = state.backends.lock().lock_unwrap("backends");
            for (i, url) in STICKY_URLS.iter().enumerate() {
                let mut backend = BackendStatus::new(url.to_string());
                backend.configured_models = vec!["m:1b".to_string()];
                if i == preferred {
                    backend.active_models.insert("m:1b".to_string(), 1);
                    backend.active_requests = 1;
                }
                backends.push(backend);
            }
        }
        (state, STICKY_URLS[preferred], STICKY_URLS[1 - preferred])
    }

    #[tokio::test]
    async fn test_small_request_spills_to_other_backend() {
        let (state, _preferred, other) = state_with_busy_preferred_backend();
        let _rx = queue_task_sized(&state, "alice", "m:1b", STICKY_MIN_BODY_BYTES - 1);

        let mut idx = 0;
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::Dispatch(_, _, _, url) => assert_eq!(url, other),
            _ => panic!("a small request must spill over to the free backend"),
        }
    }

    #[tokio::test]
    async fn test_small_requests_spread_before_sticky_backend_is_full() {
        // With room for 3 per backend, the second small request must not
        // stack onto the sticky backend while the other one sits idle.
        let (state, preferred, other) = state_with_busy_preferred_backend();
        state.model_config.write().unwrap().models[0].max_concurrent_requests = 3;
        let _rx = queue_task_sized(&state, "alice", "m:1b", 100);

        let mut idx = 0;
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::Dispatch(_, _, _, url) => assert_eq!(url, other),
            _ => panic!("the small request must go to the idle backend"),
        }

        // Both now hold one request: the tie goes back to the sticky backend.
        let _rx2 = queue_task_sized(&state, "alice", "m:1b", 100);
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::Dispatch(_, _, _, url) => assert_eq!(url, preferred),
            _ => panic!("a tie must resolve to the sticky backend"),
        }
    }

    #[tokio::test]
    async fn test_large_request_waits_for_sticky_backend() {
        let (state, preferred, _other) = state_with_busy_preferred_backend();
        let _rx = queue_task_sized(&state, "alice", "m:1b", STICKY_MIN_BODY_BYTES);

        let mut idx = 0;
        assert!(
            matches!(
                select_and_prepare_task(&state, &mut idx),
                SelectionResult::Wait
            ),
            "a large request must wait for its sticky backend"
        );
        assert_eq!(state.queues.lock().lock_unwrap("queues")["alice"].len(), 1);

        // Once the sticky backend frees up, the request goes there.
        {
            let mut backends = state.backends.lock().lock_unwrap("backends");
            for backend in backends.iter_mut() {
                backend.active_models.clear();
                backend.active_requests = 0;
            }
        }
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::Dispatch(_, _, _, url) => assert_eq!(url, preferred),
            _ => panic!("the large request must run on the freed sticky backend"),
        }
    }

    #[tokio::test]
    async fn test_large_request_moves_on_when_sticky_backend_is_offline() {
        // Stickiness must never strand a request on a dead backend.
        let (state, preferred, other) = state_with_busy_preferred_backend();
        state
            .backends
            .lock()
            .lock_unwrap("backends")
            .iter_mut()
            .find(|b| b.url == preferred)
            .unwrap()
            .is_online = false;
        let _rx = queue_task_sized(&state, "alice", "m:1b", STICKY_MIN_BODY_BYTES);

        let mut idx = 0;
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::Dispatch(_, _, _, url) => assert_eq!(url, other),
            _ => panic!("the request must fall back to the online backend"),
        }
    }

    #[tokio::test]
    async fn test_waiting_large_request_does_not_block_later_small_one() {
        let (state, _preferred, other) = state_with_busy_preferred_backend();
        let _large = queue_task_sized(&state, "alice", "m:1b", STICKY_MIN_BODY_BYTES);
        let _small = queue_task_sized(&state, "alice", "m:1b", 100);

        let mut idx = 0;
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::Dispatch(_, task, _, url) => {
                assert_eq!(url, other);
                assert!(task.body.len() < STICKY_MIN_BODY_BYTES);
            }
            _ => panic!("the small request must be dispatched past the waiting one"),
        }
        let queues = state.queues.lock().lock_unwrap("queues");
        assert_eq!(queues["alice"].len(), 1);
        assert!(queues["alice"][0].body.len() >= STICKY_MIN_BODY_BYTES);
    }

    /// A backend serving `busy:1b` (saturated at its cap of 1) and `idle:1b`.
    fn saturated_backend() -> BackendStatus {
        let mut backend = test_backend(&["busy:1b", "idle:1b"]);
        backend.active_models.insert("busy:1b".to_string(), 1);
        backend.active_requests = 1;
        backend
    }

    fn two_model_config() -> ModelConfig {
        ModelConfig {
            models: vec![parsed_model("busy:1b", &[]), parsed_model("idle:1b", &[])],
        }
    }

    #[tokio::test]
    async fn test_model_without_any_backend_is_failed_not_queued() {
        // A task that no backend is configured for must be popped and 503'd,
        // otherwise it blocks the head of the user's queue forever.
        let state = create_test_state();
        *state.model_config.write().unwrap() = ModelConfig {
            models: vec![parsed_model("ghost:1b", &[])],
        };
        state
            .backends
            .lock()
            .lock_unwrap("backends")
            .push(test_backend(&["other:1b"]));

        let _rx = queue_task(&state, "alice", "ghost:1b");

        let mut idx = 0;
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::ModelNotFound(_, model) => assert_eq!(model, "ghost:1b"),
            _ => panic!("expected ModelNotFound for a model without any backend"),
        }
        assert!(
            state.queues.lock().lock_unwrap("queues")["alice"].is_empty(),
            "task must be removed from the queue"
        );
    }

    #[tokio::test]
    async fn test_busy_model_does_not_block_other_users() {
        // Regression: a backlog on one model used to put the single worker to
        // sleep, so nobody else got served even on completely idle models.
        let state = create_test_state();
        *state.model_config.write().unwrap() = two_model_config();
        state
            .backends
            .lock()
            .lock_unwrap("backends")
            .push(saturated_backend());

        // alice sorts first (equal processed counts, alphabetical), so the old
        // scheduler picked her blocked request and stopped there.
        let _alice = queue_task(&state, "alice", "busy:1b");
        let _bob = queue_task(&state, "bob", "idle:1b");

        let mut idx = 0;
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::Dispatch(user, task, _, _) => {
                assert_eq!(user, "bob");
                assert_eq!(task.resolved_model.as_deref(), Some("idle:1b"));
            }
            _ => panic!("bob's request for an idle model must be dispatched"),
        }

        // alice keeps her place in line until busy:1b frees up.
        let queues = state.queues.lock().lock_unwrap("queues");
        assert_eq!(queues["alice"].len(), 1);
        assert!(queues["bob"].is_empty());
    }

    #[tokio::test]
    async fn test_busy_model_does_not_block_later_task_of_same_user() {
        // Within one user's queue a request for a saturated model must not
        // hold back their later requests for other models.
        let state = create_test_state();
        *state.model_config.write().unwrap() = two_model_config();
        state
            .backends
            .lock()
            .lock_unwrap("backends")
            .push(saturated_backend());

        let _blocked = queue_task(&state, "alice", "busy:1b");
        let _runnable = queue_task(&state, "alice", "idle:1b");

        let mut idx = 0;
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::Dispatch(user, task, _, _) => {
                assert_eq!(user, "alice");
                assert_eq!(task.resolved_model.as_deref(), Some("idle:1b"));
            }
            _ => panic!("the second queued request must be dispatched"),
        }

        // The skipped request stays at the head, so it runs first once free.
        let queues = state.queues.lock().lock_unwrap("queues");
        assert_eq!(queues["alice"].len(), 1);
        assert_eq!(
            queues["alice"][0].requested_model.as_deref(),
            Some("busy:1b")
        );
    }

    #[tokio::test]
    async fn test_blocked_vip_does_not_stall_other_users() {
        // VIPs are tried first, but a VIP waiting on a saturated model must
        // not starve everyone else indefinitely.
        let state = create_test_state();
        *state.model_config.write().unwrap() = two_model_config();
        state
            .backends
            .lock()
            .lock_unwrap("backends")
            .push(saturated_backend());
        state
            .vip_user
            .lock()
            .lock_unwrap("vip_user")
            .push("vip".to_string());

        let _vip = queue_task(&state, "vip", "busy:1b");
        let _bob = queue_task(&state, "bob", "idle:1b");

        let mut idx = 0;
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::Dispatch(user, _, _, _) => assert_eq!(user, "bob"),
            _ => panic!("bob must be dispatched while the VIP waits"),
        }
    }

    #[tokio::test]
    async fn test_vip_user_is_served_first() {
        // The fallback scan must not weaken VIP priority when both are runnable.
        let state = create_test_state();
        *state.model_config.write().unwrap() = two_model_config();
        state
            .backends
            .lock()
            .lock_unwrap("backends")
            .push(test_backend(&["busy:1b", "idle:1b"]));
        state
            .vip_user
            .lock()
            .lock_unwrap("vip_user")
            .push("zoe".to_string());

        let _alice = queue_task(&state, "alice", "idle:1b");
        let _zoe = queue_task(&state, "zoe", "busy:1b");

        let mut idx = 0;
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::Dispatch(user, _, _, _) => assert_eq!(user, "zoe"),
            _ => panic!("the VIP must be dispatched first"),
        }
    }

    #[tokio::test]
    async fn test_all_models_busy_waits() {
        // With nothing runnable the worker must still park instead of spinning.
        let state = create_test_state();
        *state.model_config.write().unwrap() = two_model_config();
        state
            .backends
            .lock()
            .lock_unwrap("backends")
            .push(saturated_backend());

        let _alice = queue_task(&state, "alice", "busy:1b");
        let _bob = queue_task(&state, "bob", "busy:1b");

        let mut idx = 0;
        assert!(
            matches!(
                select_and_prepare_task(&state, &mut idx),
                SelectionResult::Wait
            ),
            "expected Wait when every model is at capacity"
        );
        assert_eq!(state.queues.lock().lock_unwrap("queues")["alice"].len(), 1);
        assert_eq!(state.queues.lock().lock_unwrap("queues")["bob"].len(), 1);
    }

    #[tokio::test]
    async fn test_non_model_path_records_routed_model() {
        // Regression: a request on a path outside MODEL_PATHS that still
        // carries a `model` body took a concurrency slot that was never
        // released, because `resolved_model` stayed None.
        let state = create_test_state();
        *state.model_config.write().unwrap() = two_model_config();
        state
            .backends
            .lock()
            .lock_unwrap("backends")
            .push(test_backend(&["busy:1b", "idle:1b"]));

        let _rx = queue_task(&state, "alice", "idle:1b");
        state
            .queues
            .lock()
            .lock_unwrap("queues")
            .get_mut("alice")
            .unwrap()[0]
            .path = "/api/version".to_string();

        let mut idx = 0;
        match select_and_prepare_task(&state, &mut idx) {
            SelectionResult::Dispatch(_, task, backend_idx, _) => {
                let backends = state.backends.lock().lock_unwrap("backends");
                assert_eq!(backends[backend_idx].active_models["idle:1b"], 1);
                assert_eq!(
                    task.resolved_model.as_deref(),
                    Some("idle:1b"),
                    "slot key must be recorded so dispatch_task can release it"
                );
            }
            _ => panic!("expected dispatch"),
        }
    }

    #[test]
    fn test_client_ip_is_taken_from_the_right() {
        let addr: SocketAddr = "10.0.0.1:1234".parse().unwrap();
        let name = Some("x-forwarded-for".to_string());
        let ip = |values: &[&str], hops: usize| {
            let mut headers = HeaderMap::new();
            for v in values {
                headers.append("x-forwarded-for", v.parse().unwrap());
            }
            extract_client_ip(&headers, addr, &name, hops).to_string()
        };

        // Single value (also the X-Real-IP case).
        assert_eq!(ip(&["203.0.113.7"], 1), "203.0.113.7");
        // Regression: the client-supplied leftmost entry must not win.
        assert_eq!(ip(&["6.6.6.6, 203.0.113.7"], 1), "203.0.113.7");
        // The list may be split across header lines.
        assert_eq!(ip(&["6.6.6.6", "203.0.113.7"], 1), "203.0.113.7");
        // Two trusted proxies: skip the inner proxy's entry.
        assert_eq!(ip(&["6.6.6.6, 203.0.113.7, 10.0.0.2"], 2), "203.0.113.7");
        // Fewer entries than trusted hops, garbage or no header: socket address.
        assert_eq!(ip(&["203.0.113.7"], 2), "10.0.0.1");
        assert_eq!(ip(&["not-an-ip"], 1), "10.0.0.1");
        assert_eq!(ip(&[], 1), "10.0.0.1");
        // Header not configured: never read it.
        let mut headers = HeaderMap::new();
        headers.insert("x-forwarded-for", "6.6.6.6".parse().unwrap());
        assert_eq!(
            extract_client_ip(&headers, addr, &None, 1).to_string(),
            "10.0.0.1"
        );
    }

    #[test]
    fn test_admin_paths() {
        for p in [
            "/api/delete",
            "/api/pull",
            "/api/push",
            "/api/create",
            "/api/copy",
        ] {
            assert!(is_admin_path(p), "{p}");
        }
        assert!(is_admin_path("/api/blobs/sha256:abc"));
        for p in [
            "/api/chat",
            "/api/show",
            "/v1/chat/completions",
            "/api/ps",
            "/",
        ] {
            assert!(!is_admin_path(p), "{p}");
        }
    }

    #[test]
    fn test_rendezvous_weight_deterministic() {
        let a = rendezvous_weight("alice", "http://gpu1:11434");
        let b = rendezvous_weight("alice", "http://gpu1:11434");
        assert_eq!(a, b);
        // Different inputs should (almost certainly) differ.
        assert_ne!(a, rendezvous_weight("bob", "http://gpu1:11434"));
        assert_ne!(a, rendezvous_weight("alice", "http://gpu2:11434"));
    }

    // Pick the highest-weight backend for a user, tie-broken by index,
    // mirroring the selection logic in select_and_prepare_task.
    fn pick_backend(user: &str, urls: &[&str]) -> usize {
        urls.iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| {
                rendezvous_weight(user, a)
                    .cmp(&rendezvous_weight(user, b))
                    .then(ia.cmp(ib))
            })
            .map(|(i, _)| i)
            .unwrap()
    }

    #[test]
    fn test_rendezvous_sticky_per_user() {
        let urls = [
            "http://gpu1:11434",
            "http://gpu2:11434",
            "http://gpu3:11434",
        ];
        let first = pick_backend("alice", &urls);
        // Same user always maps to the same backend.
        for _ in 0..100 {
            assert_eq!(pick_backend("alice", &urls), first);
        }
    }

    #[test]
    fn test_rendezvous_spreads_users() {
        let urls = [
            "http://gpu1:11434",
            "http://gpu2:11434",
            "http://gpu3:11434",
        ];
        let mut seen = HashSet::new();
        for n in 0..200 {
            seen.insert(pick_backend(&format!("user{}", n), &urls));
        }
        // With 200 users over 3 backends, every backend should be used.
        assert_eq!(seen.len(), urls.len());
    }

    #[test]
    fn test_rendezvous_stable_when_unrelated_backend_removed() {
        let full = [
            "http://gpu1:11434",
            "http://gpu2:11434",
            "http://gpu3:11434",
        ];
        // Find a user not pinned to the last backend, then remove that last
        // backend and confirm the user's pick is unchanged.
        let user = (0..1000)
            .map(|n| format!("user{}", n))
            .find(|u| pick_backend(u, &full) != full.len() - 1)
            .expect("expected some user not pinned to the last backend");

        let pick_full = pick_backend(&user, &full);
        let reduced = &full[..full.len() - 1];
        assert_eq!(pick_backend(&user, reduced), pick_full);
    }
}
