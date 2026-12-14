//! Runs transfers as futures, which end where they stand when dropped: no
//! thread is left behind in a read that cannot be interrupted.
use anyhow::{anyhow, Context, Result};
use std::{
    future::Future,
    io,
    sync::{
        mpsc::{self, Receiver},
        LazyLock,
    },
    time::Duration,
};
use tokio::{
    runtime::{Builder, Runtime},
    task::AbortHandle,
};

static RUNTIME: LazyLock<io::Result<Runtime>> = LazyLock::new(|| {
    Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("crawl-transfer")
        .enable_all()
        .build()
});

/// A transfer that is dropped, closing its connection, when this is.
pub struct Transfer<T> {
    pub outcome: Receiver<T>,
    task: AbortHandle,
}
impl<T> Drop for Transfer<T> {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub fn start<T: Send + 'static>(
    transfer: impl Future<Output = T> + Send + 'static,
) -> Result<Transfer<T>> {
    let runtime = RUNTIME
        .as_ref()
        .map_err(|error| anyhow!("Crawl could not start: {error}"))?;
    let (reply, outcome) = mpsc::sync_channel(1);
    let task = runtime.spawn(async move {
        // Fails only when the caller gave up on the outcome.
        let _ = reply.send(transfer.await);
    });
    Ok(Transfer {
        outcome,
        task: task.abort_handle(),
    })
}

/// Waits for one answer of a server, but no longer than `silence`.
pub async fn within<T>(
    silence: Duration,
    answer: impl Future<Output = reqwest::Result<T>>,
) -> Result<T> {
    let answer = tokio::time::timeout(silence, answer).await;
    Ok(answer.context("Server stopped responding")??)
}
