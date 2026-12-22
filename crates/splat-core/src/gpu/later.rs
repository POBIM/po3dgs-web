use std::{future::Future, pin::Pin};

/// A result that was asked for and is collected later, usually a readback. Waiting for one at once
/// lets the GPU run out of work: it goes idle until the answer has reached this thread and the next
/// commands have reached the GPU. A step later the answer is already here.
pub(crate) enum Later<T> {
    Ready(T),
    Coming(Pin<Box<dyn Future<Output = T> + Send>>),
}

impl<T> Later<T> {
    /// Asks for the result now: a readback starts when it is first polled.
    pub async fn start(work: impl Future<Output = T> + Send + 'static) -> Self {
        Self::Coming(Box::pin(work)).poll().await
    }

    /// Looks whether the result has arrived.
    pub async fn poll(self) -> Self {
        match self {
            Self::Coming(mut work) => match futures_lite::future::poll_once(&mut work).await {
                Some(result) => Self::Ready(result),
                None => Self::Coming(work),
            },
            ready => ready,
        }
    }

    pub async fn get(self) -> T {
        match self {
            Self::Ready(result) => result,
            Self::Coming(work) => work.await,
        }
    }
}
