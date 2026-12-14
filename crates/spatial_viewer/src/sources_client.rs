//! Runs the source form's requests against the host: its source schemas,
//! and the validation of a draft before it joins the list.
//!
//! Each call goes out on a thread of its own and its answer is read on a
//! later frame, so a slow host never stalls the window.

use std::collections::VecDeque;

use bevy::{
    prelude::*,
    winit::{EventLoopProxyWrapper, WinitUserEvent},
};
use crossbeam_channel::{bounded, Receiver, TryRecvError};
use spatial_api::{
    ControlValues, SourceValidateRequest, SourceValidateResponse, SourcesSchemasResponse,
    SpatialApiClient,
};
use spatial_viewer_ui::{
    FormPurpose, PauseMenuState, SourcesForm, SourcesRequest, ValidationTicket,
};

use crate::{session_stream::SessionStreamTask, ExplorerScene};

/// What a finished request brings back.
enum Outcome {
    Schemas(Result<SourcesSchemasResponse, String>),
    Validated {
        ticket: ValidationTicket,
        sent: ControlValues,
        result: Result<SourceValidateResponse, String>,
    },
}

#[derive(Resource, Default)]
pub(crate) struct SourcesClientTask {
    queue: VecDeque<SourcesRequest>,
    in_flight: Option<(u64, Receiver<Outcome>)>,
    session: Option<String>,
}

fn run(client: SpatialApiClient, request: SourcesRequest, discovery: Option<String>) -> Outcome {
    match request {
        SourcesRequest::Schemas => Outcome::Schemas(match discovery {
            Some(id) => client
                .discovery_schemas(&id)
                .map(|schemas| SourcesSchemasResponse { schemas }),
            None => client.source_schemas(),
        }),
        SourcesRequest::Validate {
            ticket,
            plugin_id,
            config,
        } => {
            let result = if let Some(session_id) = discovery {
                client
                    .discovery_validate(&spatial_api::ValidatePool {
                        session_id,
                        plugin_id,
                        config: config.clone(),
                    })
                    .map(|r| SourceValidateResponse {
                        valid: r.valid,
                        normalized: Some(r.normalized),
                        error: r.error,
                    })
            } else {
                client.validate_source(&SourceValidateRequest {
                    plugin_id,
                    config: config.clone(),
                })
            };
            Outcome::Validated {
                ticket,
                sent: config,
                result,
            }
        }
    }
}

/// Hands the form's requests to the host and its answers back.
pub(crate) fn drive_sources(
    pause: Option<Res<PauseMenuState>>,
    mut form: ResMut<SourcesForm>,
    mut task: ResMut<SourcesClientTask>,
    scene: Res<ExplorerScene>,
    session: Option<Res<SessionStreamTask>>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
) {
    let id = session
        .as_ref()
        .and_then(|s| s.session_id())
        .map(str::to_owned);
    let discovery = pause.is_some_and(|p| p.discovering());
    let purpose = if discovery {
        FormPurpose::Discovery
    } else {
        FormPurpose::Source
    };
    if task.session != id || form.purpose() != purpose {
        task.session = id.clone();
        task.queue.clear();
        task.in_flight = None;
        if form.purpose() == purpose {
            form.reset_schema()
        } else {
            form.switch(purpose)
        }
    }
    let connected = session.as_deref().is_some_and(|session| {
        session.connected()
            && if discovery {
                !session.discovery.1.crawlers.is_empty() && id.is_some()
            } else {
                session.supports_dynamic_sources()
            }
    });
    if form.connected() != connected {
        form.set_connected(connected);
    }
    if connected {
        form.request_schemas();
    }
    let requests = form.take_requests();
    if !connected {
        task.queue.clear();
    } else {
        for request in requests {
            if !task.queue.contains(&request) {
                task.queue.push_back(request);
            }
        }
    }

    if task
        .in_flight
        .as_ref()
        .is_some_and(|(generation, _)| *generation != form.generation())
    {
        task.in_flight = None;
    }
    if let Some((_, outcome)) = &task.in_flight {
        match outcome.try_recv() {
            Ok(outcome) => {
                task.in_flight = None;
                match outcome {
                    Outcome::Schemas(Ok(answer)) => form.show_schemas(answer.schemas),
                    Outcome::Schemas(Err(error)) => form.fail(error),
                    Outcome::Validated {
                        ticket,
                        sent,
                        result: Ok(response),
                    } => form.validated(&ticket, sent, response),
                    Outcome::Validated {
                        ticket,
                        result: Err(error),
                        ..
                    } => {
                        if form.awaiting(&ticket) {
                            form.fail(error)
                        }
                    }
                }
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                task.in_flight = None;
                form.fail("The source request ended unexpectedly.");
            }
        }
    }

    if task.in_flight.is_none() {
        if let Some(request) = task.queue.pop_front() {
            let client = scene.client.clone();
            let wake = proxy.map(|proxy| (**proxy).clone());
            let (send, outcome) = bounded(1);
            std::thread::spawn(move || {
                let _ = send.send(run(client, request, if discovery { id } else { None }));
                if let Some(wake) = wake {
                    let _ = wake.send_event(WinitUserEvent::WakeUp);
                }
            });
            task.in_flight = Some((form.generation(), outcome));
        }
    }
}
