//! The agent's loop driven by a scripted model: a fake session whose logits
//! always pick the script's next token.

use super::convo::tests::formats;
use super::*;
use crate::gguf::Gguf;
use brisk_engine::engine::HiddenSink;

/// A session that "predicts" a script, and records what it evaluated.
struct Scripted {
    script: Vec<Token>,
    next: usize,
    vocab: usize,
    evaluated: Vec<Token>,
    logits: Vec<f32>,
    evals: usize,
}

impl Scripted {
    fn new(script: Vec<Token>, vocab: usize) -> Scripted {
        Scripted {
            script,
            next: 0,
            vocab,
            evaluated: Vec::new(),
            logits: Vec::new(),
            evals: 0,
        }
    }

    fn row(&mut self) -> Vec<f32> {
        let mut row = vec![0.0f32; self.vocab];
        let t = self.script.get(self.next).copied().unwrap_or(0);
        self.next += 1;
        row[t as usize] = 100.0;
        row
    }
}

impl Engine for Scripted {
    fn eval(&mut self, tokens: &[Token]) -> brisk_engine::Result<&[f32]> {
        self.evaluated.extend_from_slice(tokens);
        self.evals += 1;
        self.logits = self.row();
        Ok(&self.logits)
    }
    fn eval_all(&mut self, tokens: &[Token]) -> brisk_engine::Result<&[f32]> {
        self.evaluated.extend_from_slice(tokens);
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
        let script: Vec<Token> = script_for(name)
            .iter()
            .flat_map(|t| tok.encode(t.as_bytes(), true))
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
                b"Fix add() in calc.py.",
                &mut || {
                    users += 1;
                    None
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
        assert_eq!(session.evals, 3 + totals.generated, "{name}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn the_loop_stops_at_max_steps_and_a_full_context() {
    let (name, bytes) = formats().remove(0);
    let file = Gguf::parse(&bytes).unwrap();
    let tok = Tokenizer::new(&file).unwrap();
    let dir = scratch("limits");
    let call = "</think><tool_call>\n<function=list_dir>\n</function>\n</tool_call><|im_end|>";
    let script: Vec<Token> = (0..10).flat_map(|_| tok.encode(call.as_bytes(), true)).collect();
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
    agent.run(b"look", &mut || None, &mut |_| Approval::No).unwrap();
    assert_eq!((agent.totals.end, agent.totals.steps), ("max-steps", 3), "{name}");
    drop(agent);
    // a context that the prompt alone nearly fills
    let mut session = Scripted::new(script, tok.vocab_size());
    let renderer = Renderer::new(&tok, ChatFile::of(&file), tools::definitions(), Vec::new()).unwrap();
    let tools = Tools::new(&dir, false, Vec::new(), false).unwrap();
    let mut agent = Agent::new(&mut session, &tok, renderer, tools, sampler, None, 3000, 50, true, None);
    agent.run(b"look", &mut || None, &mut |_| Approval::No).unwrap();
    assert_eq!(agent.totals.end, "context-full", "{name}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn defaults_and_arguments() {
    let o = parse_args(&["m.gguf".to_string(), "--yes".to_string(), "fix it".to_string()]).unwrap();
    assert!(o.yes && o.task == b"fix it" && o.max_steps == 50);
    assert!(parse_args(&["m.gguf".to_string()]).is_err());
    assert!(parse_args(&["m.gguf".to_string(), "--bogus".to_string(), "x".to_string()]).is_err());
    assert!(parse_args(&["m.gguf".to_string(), "a".to_string(), "b".to_string()]).is_err());
    assert_eq!(
        call_name(b"<function=read_file>\n</function>"),
        Some(b"read_file".to_vec())
    );
    assert_eq!(call_name(br#"{"name":"x","args":{}}"#), Some(b"x".to_vec()));
    assert_eq!(call_brief(b"run", br#"{"command":"ls\n-la"}"#), "run $ ls -la");
}
