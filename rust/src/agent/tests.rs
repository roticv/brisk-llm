//! The agent's loop driven by a scripted model: a fake session whose logits
//! always pick the script's next token.

use super::convo::tests::formats;
use super::input::{Prompted, Signal};
use super::*;
use crate::gguf::Gguf;
use brisk_engine::engine::HiddenSink;

/// A session that "predicts" a script of turns, and records what it evaluated. It
/// offers the current turn's next token; evaluating exactly that token (the agent took
/// it) moves on within the turn, and any other evaluation once the turn has begun (a
/// prompt after it ended, or was interrupted) moves on to the next turn.
struct Scripted {
    turns: Vec<Vec<Token>>,
    turn: usize,
    pos: usize,
    vocab: usize,
    evaluated: Vec<Token>,
    logits: Vec<f32>,
}

impl Scripted {
    fn new(turns: Vec<Vec<Token>>, vocab: usize) -> Scripted {
        Scripted {
            turns,
            turn: 0,
            pos: 0,
            vocab,
            evaluated: Vec::new(),
            logits: Vec::new(),
        }
    }

    fn offered(&self) -> Token {
        self.turns
            .get(self.turn)
            .and_then(|t| t.get(self.pos))
            .copied()
            .unwrap_or(0)
    }

    fn row(&self) -> Vec<f32> {
        let mut row = vec![0.0f32; self.vocab];
        row[self.offered() as usize] = 100.0;
        row
    }

    fn take(&mut self, tokens: &[Token]) {
        self.evaluated.extend_from_slice(tokens);
        if tokens.len() == 1 && tokens[0] == self.offered() {
            self.pos += 1;
        } else if self.pos > 0 {
            self.turn += 1;
            self.pos = 0;
        }
    }
}

impl Engine for Scripted {
    fn eval(&mut self, tokens: &[Token]) -> brisk_engine::Result<&[f32]> {
        self.take(tokens);
        self.logits = self.row();
        Ok(&self.logits)
    }
    fn eval_all(&mut self, tokens: &[Token]) -> brisk_engine::Result<&[f32]> {
        self.take(tokens);
        let mut all = Vec::new();
        for _ in tokens {
            all.extend(self.row());
        }
        self.logits = all;
        Ok(&self.logits)
    }
    fn rollback(&mut self, position: usize) -> brisk_engine::Result<()> {
        self.evaluated.truncate(position);
        Ok(())
    }
    fn position(&self) -> usize {
        self.evaluated.len()
    }
    fn set_hidden_sink(&mut self, _sink: Option<HiddenSink>) {}
}

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("brisk-agent-loop-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The model's turns, as text in each format.
fn script_for(name: &str) -> Vec<&'static str> {
    if name == "qwen4" {
        vec![
            "I should read it.</think><tool_call>\n<function=read_file>\n<parameter=path>\ncalc.py\n</parameter>\n</function>\n</tool_call><|im_end|>",
            "It subtracts.</think>Fixing it.<tool_call>\n<function=edit_file>\n<parameter=path>\ncalc.py\n</parameter>\n<parameter=old_text>\nreturn a - b\n</parameter>\n<parameter=new_text>\nreturn a + b\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=run>\n<parameter=command>\ncat calc.py\n</parameter>\n</function>\n</tool_call><|im_end|>",
            "Done.</think>Fixed add() in calc.py.<|im_end|>",
        ]
    } else {
        vec![
            "<|message_model|><|content_thinking|>I should read it.<|end_message|><|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"calc.py\"}}<|end_message|><|content_model_end_sampling|>",
            "<|message_model|><|content_thinking|>It subtracts.<|end_message|><|message_model|><|content_text|>Fixing it.<|end_message|><|message_model|>edit_file<|content_invoke_tool_json|>{\"name\":\"edit_file\",\"args\":{\"new_text\":\"return a + b\",\"old_text\":\"return a - b\",\"path\":\"calc.py\"}}<|end_message|><|message_model|>run<|content_invoke_tool_json|>{\"name\":\"run\",\"args\":{\"command\":\"cat calc.py\"}}<|end_message|><|content_model_end_sampling|>",
            "<|message_model|><|content_thinking|>Done.<|end_message|><|message_model|><|content_text|>Fixed add() in calc.py.<|end_message|><|content_model_end_sampling|>",
        ]
    }
}

#[test]
fn the_loop_runs_a_scripted_model() {
    for (name, bytes) in formats() {
        let file = Gguf::parse(&bytes).unwrap();
        let tok = Tokenizer::new(&file).unwrap();
        let dir = scratch(name);
        std::fs::write(dir.join("calc.py"), "def add(a, b):\n    return a - b\n").unwrap();
        let script: Vec<Vec<Token>> = script_for(name)
            .iter()
            .map(|t| tok.encode(t.as_bytes(), true))
            .collect();
        let mut session = Scripted::new(script, tok.vocab_size());
        let renderer = Renderer::new(&tok, ChatFile::of(&file), tools::definitions(), Vec::new()).unwrap();
        let tools = Tools::new(&dir, true, Vec::new(), false).unwrap();
        let sampler = SamplerConfig {
            temperature: 0.0,
            ..SamplerConfig::default()
        };
        let mut agent = Agent::new(
            &mut session,
            &tok,
            renderer,
            tools,
            sampler,
            None,
            1 << 16,
            10,
            true,
            None,
        );
        let mut users = 0;
        agent
            .run(
                Some(b"Fix add() in calc.py."),
                &mut || {
                    users += 1;
                    Prompted::End
                },
                &mut |_| Approval::No,
            )
            .unwrap();
        let totals = agent.totals.clone();
        assert_eq!(totals.end, "done", "{name}");
        assert_eq!(totals.steps, 3, "{name}");
        assert_eq!(totals.tool_calls, 3, "{name}");
        assert_eq!(totals.tool_errors, 0, "{name}");
        assert_eq!(totals.deviation, 0, "{name}");
        assert_eq!(totals.resyncs, 0, "{name}");
        let roles: Vec<&str> = agent.msgs.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [
                "system",
                "user",
                "assistant",
                "tool",
                "assistant",
                "tool",
                "tool",
                "assistant"
            ],
            "{name}"
        );
        assert_eq!(agent.msgs[7].content, b"Fixed add() in calc.py.", "{name}");
        assert_eq!(agent.msgs[4].reasoning, b"It subtracts.", "{name}");
        assert!(
            String::from_utf8_lossy(&agent.msgs[6].content).contains("return a + b\n[exit code 0]"),
            "{name}"
        );
        // Every token was evaluated once: what the prefills evaluated and what was generated
        // add up to what the session holds, and that is the full render of the conversation
        // (but for the closing of the last turn, which nothing evaluated).
        let held = agent.session.position();
        assert_eq!(
            totals.prompt_tokens + totals.generated,
            held,
            "{name}: tokens evaluated twice"
        );
        let msgs = agent.msgs.clone();
        let full = agent.renderer.encode(&msgs, false).unwrap();
        drop(agent);
        assert!(full.starts_with(&session.evaluated), "{name}");
        assert_eq!(&full[..held], &session.evaluated[..], "{name}");
        assert_eq!(users, 1);
        assert_eq!(
            std::fs::read_to_string(dir.join("calc.py")).unwrap(),
            "def add(a, b):\n    return a + b\n"
        );
        // three prefills, and one eval per generated token but each turn's end
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn reasoning_past_the_budget_is_closed_and_the_model_acts() {
    for (name, bytes) in formats() {
        let file = Gguf::parse(&bytes).unwrap();
        let tok = Tokenizer::new(&file).unwrap();
        let dir = scratch(&format!("budget-{name}"));
        std::fs::write(dir.join("calc.py"), "def add(a, b):\n    return a - b\n").unwrap();
        // Turn 0 deliberates past the budget without ending its reasoning; once the note
        // and the end tag are evaluated, the scripted session goes on with turn 1: a call.
        let endless = "hmm ".repeat(REASONING_BUDGET + 100);
        let (open, call, last) = if name == "qwen4" {
            (
                String::new(),
                "<tool_call>\n<function=read_file>\n<parameter=path>\ncalc.py\n</parameter>\n</function>\n</tool_call><|im_end|>",
                "Read.</think>It subtracts.<|im_end|>",
            )
        } else {
            (
                "<|message_model|><|content_thinking|>".to_string(),
                "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"calc.py\"}}<|end_message|><|content_model_end_sampling|>",
                "<|message_model|><|content_thinking|>Read.<|end_message|><|message_model|><|content_text|>It subtracts.<|end_message|><|content_model_end_sampling|>",
            )
        };
        let script: Vec<Vec<Token>> = [format!("{open}{endless}"), call.to_string(), last.to_string()]
            .iter()
            .map(|t| tok.encode(t.as_bytes(), true))
            .collect();
        let mut session = Scripted::new(script, tok.vocab_size());
        let renderer = Renderer::new(&tok, ChatFile::of(&file), tools::definitions(), Vec::new()).unwrap();
        let tools = Tools::new(&dir, true, Vec::new(), false).unwrap();
        let sampler = SamplerConfig {
            temperature: 0.0,
            ..SamplerConfig::default()
        };
        let mut agent = Agent::new(
            &mut session,
            &tok,
            renderer,
            tools,
            sampler,
            None,
            1 << 16,
            10,
            true,
            None,
        );
        agent
            .run(Some(b"What does add() do?"), &mut || Prompted::End, &mut |_| {
                Approval::No
            })
            .unwrap();
        let totals = agent.totals.clone();
        assert_eq!(totals.end, "done", "{name}");
        assert_eq!(
            (totals.steps, totals.tool_calls, totals.tool_errors),
            (2, 1, 0),
            "{name}"
        );
        let first = &agent.msgs[2];
        assert_eq!(first.role, "assistant", "{name}");
        assert_eq!(first.calls.len(), 1, "{name}: the call after the budget");
        let reasoning = String::from_utf8_lossy(&first.reasoning);
        assert!(reasoning.starts_with("hmm hmm"), "{name}");
        assert!(
            reasoning
                .trim_end()
                .ends_with("Now I act on what I have worked out so far."),
            "{name}"
        );
        assert_eq!(agent.msgs.last().unwrap().content, b"It subtracts.", "{name}");
        drop(agent);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn a_call_that_does_not_parse_is_answered_not_taken_for_the_answer() {
    let (name, bytes) = formats().remove(0);
    assert_eq!(name, "qwen4");
    let file = Gguf::parse(&bytes).unwrap();
    let tok = Tokenizer::new(&file).unwrap();
    let dir = scratch("malformed");
    std::fs::write(dir.join("calc.py"), "def add(a, b):\n    return a - b\n").unwrap();
    let script: Vec<Vec<Token>> = [
        "I should read it.</think><tool_call>\nnot a call at all\n</tool_call><|im_end|>",
        "Again.</think><tool_call>\n<function=read_file>\n<parameter=path>\ncalc.py\n</parameter>\n</function>\n</tool_call><|im_end|>",
        "Done.</think>It subtracts.<|im_end|>",
    ]
    .iter()
    .map(|t| tok.encode(t.as_bytes(), true))
    .collect();
    let mut session = Scripted::new(script, tok.vocab_size());
    let renderer = Renderer::new(&tok, ChatFile::of(&file), tools::definitions(), Vec::new()).unwrap();
    let tools = Tools::new(&dir, true, Vec::new(), false).unwrap();
    let sampler = SamplerConfig {
        temperature: 0.0,
        ..SamplerConfig::default()
    };
    let mut agent = Agent::new(
        &mut session,
        &tok,
        renderer,
        tools,
        sampler,
        None,
        1 << 16,
        10,
        true,
        None,
    );
    agent
        .run(Some(b"What does add() do?"), &mut || Prompted::End, &mut |_| {
            Approval::No
        })
        .unwrap();
    let roles: Vec<&str> = agent.msgs.iter().map(|m| m.role).collect();
    assert_eq!(
        roles,
        ["system", "user", "assistant", "user", "assistant", "tool", "assistant"]
    );
    assert_eq!(agent.msgs[3].content, MALFORMED_NOTE.as_bytes());
    assert_eq!(agent.totals.end, "done");
    assert_eq!(agent.msgs[6].content, b"It subtracts.");
    drop(agent);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_loop_stops_at_max_steps_and_a_full_context() {
    let (name, bytes) = formats().remove(0);
    let file = Gguf::parse(&bytes).unwrap();
    let tok = Tokenizer::new(&file).unwrap();
    let dir = scratch("limits");
    let call = "</think><tool_call>\n<function=list_dir>\n</function>\n</tool_call><|im_end|>";
    let script: Vec<Vec<Token>> = (0..10).map(|_| tok.encode(call.as_bytes(), true)).collect();
    let sampler = SamplerConfig {
        temperature: 0.0,
        ..SamplerConfig::default()
    };
    let mut session = Scripted::new(script.clone(), tok.vocab_size());
    let renderer = Renderer::new(&tok, ChatFile::of(&file), tools::definitions(), Vec::new()).unwrap();
    let tools = Tools::new(&dir, false, Vec::new(), false).unwrap();
    let mut agent = Agent::new(
        &mut session,
        &tok,
        renderer,
        tools,
        sampler,
        None,
        1 << 16,
        3,
        true,
        None,
    );
    agent
        .run(Some(b"look"), &mut || Prompted::End, &mut |_| Approval::No)
        .unwrap();
    assert_eq!((agent.totals.end, agent.totals.steps), ("max-steps", 3), "{name}");
    drop(agent);
    // a context that the prompt alone nearly fills
    let mut session = Scripted::new(script, tok.vocab_size());
    let renderer = Renderer::new(&tok, ChatFile::of(&file), tools::definitions(), Vec::new()).unwrap();
    let tools = Tools::new(&dir, false, Vec::new(), false).unwrap();
    let mut agent = Agent::new(&mut session, &tok, renderer, tools, sampler, None, 3000, 50, true, None);
    agent
        .run(Some(b"look"), &mut || Prompted::End, &mut |_| Approval::No)
        .unwrap();
    assert_eq!(agent.totals.end, "context-full", "{name}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn defaults_and_arguments() {
    let o = parse_args(&["m.gguf".to_string(), "--yes".to_string(), "fix it".to_string()]).unwrap();
    assert!(o.yes && o.task.as_deref() == Some(&b"fix it"[..]) && o.max_steps == 50);
    // no task: asked for at a terminal (main refuses without one)
    assert!(parse_args(&["m.gguf".to_string()]).unwrap().task.is_none());
    assert!(parse_args(&["m.gguf".to_string(), " ".to_string()]).is_err());
    assert!(parse_args(&["m.gguf".to_string(), "--bogus".to_string(), "x".to_string()]).is_err());
    assert!(parse_args(&["m.gguf".to_string(), "a".to_string(), "b".to_string()]).is_err());
    assert_eq!(
        call_name(b"<function=read_file>\n</function>"),
        Some(b"read_file".to_vec())
    );
    assert_eq!(call_name(br#"{"name":"x","args":{}}"#), Some(b"x".to_vec()));
    assert_eq!(call_brief(b"run", br#"{"command":"ls\n-la"}"#), "run $ ls -la");
}

/// Ctrl-C from a script: Stop at the n-th check of a point (sticky until cleared), then
/// at the next trigger's, and so on.
struct ScriptedInterrupt {
    triggers: Vec<(Point, usize)>,
    seen: std::cell::Cell<usize>,
    state: std::cell::Cell<Signal>,
    clears: std::cell::Cell<usize>,
}

impl ScriptedInterrupt {
    fn new(triggers: &[(Point, usize)]) -> ScriptedInterrupt {
        ScriptedInterrupt {
            triggers: triggers.to_vec(),
            seen: std::cell::Cell::new(0),
            state: std::cell::Cell::new(Signal::None),
            clears: std::cell::Cell::new(0),
        }
    }
}

impl Interrupt for ScriptedInterrupt {
    fn check(&self, at: Point) -> Signal {
        if let Some(&(point, nth)) = self.triggers.get(self.clears.get()) {
            if at == point && self.state.get() == Signal::None {
                self.seen.set(self.seen.get() + 1);
                if self.seen.get() == nth {
                    self.state.set(Signal::Stop);
                }
            }
        }
        self.state.get()
    }
    fn clear(&self) {
        if self.state.get() != Signal::None {
            self.clears.set(self.clears.get() + 1);
            self.seen.set(0);
        }
        self.state.set(Signal::None);
    }
}

/// Runs a conversation of scripted turns with an interrupt; checks that the session holds
/// the full render (but the last turn's closing) and evaluated every token once.
fn interrupted_run(
    name: &str,
    bytes: &[u8],
    turns: &[&str],
    interrupt: ScriptedInterrupt,
    replies: Vec<&str>,
) -> Vec<Msg> {
    let file = Gguf::parse(bytes).unwrap();
    let tok = Tokenizer::new(&file).unwrap();
    let dir = scratch(&format!("interrupt-{name}-{:?}", interrupt.triggers[0].0));
    std::fs::write(dir.join("calc.py"), "def add(a, b):\n    return a - b\n").unwrap();
    let script: Vec<Vec<Token>> = turns.iter().map(|t| tok.encode(t.as_bytes(), true)).collect();
    let mut session = Scripted::new(script, tok.vocab_size());
    let renderer = Renderer::new(&tok, ChatFile::of(&file), tools::definitions(), Vec::new()).unwrap();
    let tools = Tools::new(&dir, true, Vec::new(), true).unwrap();
    let sampler = SamplerConfig {
        temperature: 0.0,
        ..SamplerConfig::default()
    };
    let mut agent = Agent::new(
        &mut session,
        &tok,
        renderer,
        tools,
        sampler,
        None,
        1 << 16,
        10,
        true,
        None,
    );
    let interrupt = Rc::new(interrupt);
    agent.interrupt = interrupt.clone();
    let mut replies: std::collections::VecDeque<&str> = replies.into();
    agent
        .run(
            Some(b"Fix add() in calc.py."),
            &mut || match replies.pop_front() {
                Some(r) => Prompted::Message(r.as_bytes().to_vec()),
                None => Prompted::End,
            },
            &mut |_| Approval::No,
        )
        .unwrap();
    assert_eq!(
        interrupt.clears.get(),
        interrupt.triggers.len(),
        "{name}: every interrupt was handled"
    );
    let totals = agent.totals.clone();
    assert_eq!(totals.end, "done", "{name}");
    assert_eq!(totals.deviation, 0, "{name}");
    let held = agent.session.position();
    assert_eq!(
        totals.prompt_tokens + totals.generated,
        held,
        "{name}: tokens evaluated twice"
    );
    let msgs = agent.msgs.clone();
    let full = agent.renderer.encode(&msgs, false).unwrap();
    drop(agent);
    assert_eq!(
        &full[..held],
        &session.evaluated[..],
        "{name}: the cache is not the full render"
    );
    std::fs::remove_dir_all(&dir).unwrap();
    msgs
}

#[test]
fn an_interrupted_turn_is_closed_and_the_conversation_goes_on() {
    for (name, bytes) in formats() {
        // The model is stopped five tokens into its reasoning, then calls run (a long
        // command, stopped too) and read_file (not run), then answers.
        let turns: Vec<&str> = if name == "qwen4" {
            vec![
                "I should read it first.",
                "</think><tool_call>\n<function=run>\n<parameter=command>\nsleep 30\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=read_file>\n<parameter=path>\ncalc.py\n</parameter>\n</function>\n</tool_call><|im_end|>",
                "Done.</think>Stopped as asked.<|im_end|>",
            ]
        } else {
            vec![
                "<|message_model|><|content_thinking|>I should read it first.",
                "<|message_model|>run<|content_invoke_tool_json|>{\"name\":\"run\",\"args\":{\"command\":\"sleep 30\"}}<|end_message|><|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"calc.py\"}}<|end_message|><|content_model_end_sampling|>",
                "<|message_model|><|content_text|>Stopped as asked.<|end_message|><|content_model_end_sampling|>",
            ]
        };
        let msgs = interrupted_run(
            name,
            &bytes,
            &turns,
            ScriptedInterrupt::new(&[(Point::Token, 6), (Point::Tool, 20)]),
            vec!["Go on, but run nothing long.", "Never mind."],
        );
        let roles: Vec<&str> = msgs.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [
                "system",
                "user",
                "assistant",
                "user",
                "assistant",
                "tool",
                "tool",
                "user",
                "assistant"
            ],
            "{name}"
        );
        // what it wrote is kept; the next message tells it
        assert!(!msgs[2].reasoning.is_empty() && msgs[2].calls.is_empty(), "{name}");
        assert!(msgs[3].content.starts_with(INTERRUPTED_NOTE.as_bytes()), "{name}");
        let result = String::from_utf8_lossy(&msgs[5].content).into_owned();
        assert!(result.contains("[interrupted by the user"), "{name}: {result}");
        assert_eq!(msgs[6].content, NOT_RUN.as_bytes(), "{name}");
        assert!(msgs[7].content.starts_with(INTERRUPTED_NOTE.as_bytes()), "{name}");
    }
}

#[test]
fn an_interrupted_prompt_is_taken_up_again() {
    let (name, bytes) = formats().remove(0);
    let turns = ["</think>Hello.<|im_end|>"];
    // the first prompt (thousands of byte tokens) is stopped before its third batch
    let msgs = interrupted_run(
        name,
        &bytes,
        &turns,
        ScriptedInterrupt::new(&[(Point::Prefill, 3)]),
        vec!["Say hello."],
    );
    let roles: Vec<&str> = msgs.iter().map(|m| m.role).collect();
    assert_eq!(roles, ["system", "user", "user", "assistant"]);
}

#[test]
fn an_interrupt_during_a_call_cuts_the_whole_turn() {
    // after the user's no at the approval prompt (Ctrl-C there), the other calls do not run
    let (name, bytes) = formats().remove(0);
    let turns = [
        "</think><tool_call>\n<function=list_dir>\n</function>\n</tool_call><tool_call>\n<function=list_dir>\n</function>\n</tool_call><|im_end|>",
        "</think>OK.<|im_end|>",
    ];
    let msgs = interrupted_run(
        name,
        &bytes,
        &turns,
        ScriptedInterrupt::new(&[(Point::Tool, 1)]),
        vec!["fine"],
    );
    assert_eq!(msgs[4].content, NOT_RUN.as_bytes());
    assert_eq!(msgs[5].role, "user");
}
