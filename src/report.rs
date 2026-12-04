// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Progress reporting shared by the CLI and the TUI. The pipeline takes a
//! `&dyn Fn(Event)` so the caller decides where status goes (stderr, a channel).

pub enum Event {
    /// A human-readable status line.
    Log(String),
    /// Coarse progress through the direction-estimation forward passes.
    Progress { done: usize, total: usize },
}

/// Convenience for emitting a log line.
pub fn log(report: &dyn Fn(Event), msg: impl Into<String>) {
    report(Event::Log(msg.into()));
}
