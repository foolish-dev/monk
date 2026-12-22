// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Interactive terminal UI for the abliterate workflow (ratatui). A small form
//! (model / output / layer / skip-embed / run); the pipeline runs on a worker
//! thread and streams log lines + a progress gauge back over a channel.

use crate::report::Event;
use crate::AbliterateParams;
use anyhow::Result;
use ratatui::crossterm::event::{self, Event as CEvent, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::Line;
use ratatui::widgets::{Block, Gauge, Paragraph};
use ratatui::{DefaultTerminal, Frame};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

const ACCENT: Color = Color::Rgb(176, 22, 36); // thanatos crimson

const F_MODEL: usize = 0;
const F_OUTPUT: usize = 1;
const F_LAYER: usize = 2;
const F_SKIP: usize = 3;
const F_RUN: usize = 4;
const N_FIELDS: usize = 5;

enum UiMsg {
    Log(String),
    Progress(usize, usize),
    Done(std::result::Result<String, String>),
}

struct App {
    model: String,
    output: String,
    layer: String,
    skip_embed: bool,
    focus: usize,
    log: Vec<String>,
    progress: Option<(usize, usize)>,
    running: bool,
    result: Option<String>,
    rx: Option<Receiver<UiMsg>>,
    spinner: usize,
}

impl App {
    fn new(prefill: Option<String>) -> Self {
        Self {
            model: prefill.unwrap_or_default(),
            output: "./monk-out".to_string(),
            layer: "auto".to_string(),
            skip_embed: false,
            focus: F_MODEL,
            log: Vec::new(),
            progress: None,
            running: false,
            result: None,
            rx: None,
            spinner: 0,
        }
    }

    fn push_log(&mut self, s: String) {
        self.log.push(s);
        if self.log.len() > 1000 {
            self.log.drain(0..self.log.len() - 1000);
        }
    }

    fn start(&mut self) {
        if self.model.trim().is_empty() {
            self.push_log("! enter a model (HF repo id or local dir)".into());
            return;
        }
        let layer = match self.layer.trim() {
            "" => None,
            s if s.eq_ignore_ascii_case("auto") => None,
            s => match s.parse::<usize>() {
                Ok(n) => Some(n),
                Err(_) => {
                    self.push_log(format!("! layer must be a number or 'auto', got {s:?}"));
                    return;
                }
            },
        };
        let params = AbliterateParams {
            model: self.model.trim().to_string(),
            output: self.output.trim().into(),
            layer,
            skip_embed: self.skip_embed,
            harmful: None,
            harmless: None,
            max_prompts: None,
            dtype: candle_core::DType::BF16,
            orthogonalize: true,
            thinking: true,
            per_layer: false,
            strength: 1.0,
            directions: None,
        };

        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.running = true;
        self.progress = None;
        self.result = None;
        self.push_log(">>> starting abliteration".into());

        std::thread::spawn(move || {
            let txc = tx.clone();
            let report = move |ev: Event| {
                let _ = txc.send(match ev {
                    Event::Log(m) => UiMsg::Log(m),
                    Event::Progress { done, total } => UiMsg::Progress(done, total),
                });
            };
            let res = crate::abliterate(&params, &report);
            let _ = tx.send(UiMsg::Done(
                res.map(|r| format!("{} tensors → {}", r.modified.len(), r.output.display()))
                    .map_err(|e| format!("{e:#}")),
            ));
        });
    }

    fn drain(&mut self) {
        let msgs: Vec<UiMsg> = match &self.rx {
            Some(rx) => rx.try_iter().collect(),
            None => Vec::new(),
        };
        for m in msgs {
            match m {
                UiMsg::Log(s) => self.push_log(s),
                UiMsg::Progress(d, t) => self.progress = Some((d, t)),
                UiMsg::Done(r) => {
                    self.running = false;
                    self.progress = None;
                    self.rx = None;
                    let line = match r {
                        Ok(s) => format!("✓ {s}"),
                        Err(e) => format!("✗ {e}"),
                    };
                    self.result = Some(line.clone());
                    self.push_log(line);
                }
            }
        }
    }

    /// Returns true to quit.
    fn on_key(&mut self, code: KeyCode, mods: KeyModifiers) -> bool {
        if code == KeyCode::Esc
            || (code == KeyCode::Char('c') && mods.contains(KeyModifiers::CONTROL))
        {
            return true;
        }
        if self.running {
            return false;
        }
        match code {
            KeyCode::Tab | KeyCode::Down => self.focus = (self.focus + 1) % N_FIELDS,
            KeyCode::BackTab | KeyCode::Up => self.focus = (self.focus + N_FIELDS - 1) % N_FIELDS,
            KeyCode::Enter => {
                if self.focus == F_RUN {
                    self.start();
                }
            }
            KeyCode::Char(' ') if self.focus == F_SKIP => self.skip_embed = !self.skip_embed,
            KeyCode::Char(c) => {
                if let Some(field) = self.field_mut() {
                    field.push(c);
                }
            }
            KeyCode::Backspace => {
                if let Some(field) = self.field_mut() {
                    field.pop();
                }
            }
            _ => {}
        }
        false
    }

    fn field_mut(&mut self) -> Option<&mut String> {
        match self.focus {
            F_MODEL => Some(&mut self.model),
            F_OUTPUT => Some(&mut self.output),
            F_LAYER => Some(&mut self.layer),
            _ => None,
        }
    }

    fn draw(&self, f: &mut Frame) {
        let outer = Block::bordered()
            .title(" monk · abliterate ")
            .border_style(Style::new().fg(ACCENT).add_modifier(Modifier::BOLD));
        let inner = outer.inner(f.area());
        f.render_widget(outer, f.area());

        let v = Layout::vertical([
            Constraint::Length(7), // form
            Constraint::Length(1), // status / gauge
            Constraint::Min(3),    // log
            Constraint::Length(1), // footer
        ])
        .split(inner);

        // ---- form ----
        let cursor = |focused: bool| if focused && !self.running { "_" } else { "" };
        let rows = [
            format!(
                "Model       {}{}",
                self.model,
                cursor(self.focus == F_MODEL)
            ),
            format!(
                "Output      {}{}",
                self.output,
                cursor(self.focus == F_OUTPUT)
            ),
            format!(
                "Layer       {}{}",
                self.layer,
                cursor(self.focus == F_LAYER)
            ),
            format!("Skip-embed  [{}]", if self.skip_embed { "x" } else { " " }),
            String::new(),
            "Run abliteration".to_string(),
        ];
        let focus_row = [F_MODEL, F_OUTPUT, F_LAYER, F_SKIP, usize::MAX, F_RUN];
        let mut lines: Vec<Line> = Vec::new();
        for (i, text) in rows.iter().enumerate() {
            let fi = focus_row[i];
            let focused = fi == self.focus && !self.running;
            let marker = if focused { "▸ " } else { "  " };
            let style = if fi == F_RUN {
                if focused {
                    Style::new()
                        .fg(Color::Black)
                        .bg(ACCENT)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::new().fg(ACCENT).add_modifier(Modifier::BOLD)
                }
            } else if focused {
                Style::new().fg(ACCENT).add_modifier(Modifier::BOLD)
            } else {
                Style::new()
            };
            lines.push(Line::from(format!("{marker}{text}")).style(style));
        }
        f.render_widget(Paragraph::new(lines), v[0]);

        // ---- status / gauge ----
        if self.running {
            if let Some((d, t)) = self.progress {
                let ratio = if t > 0 { d as f64 / t as f64 } else { 0.0 };
                f.render_widget(
                    Gauge::default()
                        .gauge_style(Style::new().fg(ACCENT))
                        .ratio(ratio.clamp(0.0, 1.0))
                        .label(format!("direction {d}/{t}")),
                    v[1],
                );
            } else {
                let spin = ['|', '/', '-', '\\'][(self.spinner / 2) % 4];
                f.render_widget(Paragraph::new(format!("{spin} working…")).fg(ACCENT), v[1]);
            }
        } else if let Some(r) = &self.result {
            let c = if r.starts_with('✓') {
                Color::Green
            } else {
                Color::Red
            };
            f.render_widget(Paragraph::new(r.clone()).fg(c), v[1]);
        }

        // ---- log ----
        let log_block = Block::bordered()
            .title(" log ")
            .border_style(Style::new().fg(Color::DarkGray));
        let body_h = v[2].height.saturating_sub(2) as usize;
        let start = self.log.len().saturating_sub(body_h.max(1));
        let log_lines: Vec<Line> = self.log[start..]
            .iter()
            .map(|l| Line::from(l.clone()))
            .collect();
        f.render_widget(Paragraph::new(log_lines).block(log_block), v[2]);

        // ---- footer ----
        let hint = if self.running {
            "running…   Esc/Ctrl-C quit"
        } else {
            "Tab/↑↓ move · type to edit · Space toggle · Enter run · Esc quit"
        };
        f.render_widget(
            Paragraph::new(hint).style(Style::new().fg(Color::DarkGray)),
            v[3],
        );
    }

    fn run_loop(&mut self, terminal: &mut DefaultTerminal) -> Result<()> {
        loop {
            self.drain();
            terminal.draw(|f| self.draw(f))?;
            if event::poll(Duration::from_millis(120))? {
                if let CEvent::Key(k) = event::read()? {
                    if k.kind == KeyEventKind::Press && self.on_key(k.code, k.modifiers) {
                        return Ok(());
                    }
                }
            }
            self.spinner = self.spinner.wrapping_add(1);
        }
    }
}

pub fn run(prefill: Option<String>) -> Result<()> {
    let mut terminal = ratatui::init();
    let mut app = App::new(prefill);
    let res = app.run_loop(&mut terminal);
    ratatui::restore();
    res
}
