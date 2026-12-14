//! Chat prompt construction from the model's Jinja chat template.

use minijinja::{Environment, context};
use serde::Serialize;

use crate::error::{Error, Result};
use crate::tokenizer::{TokenId, Tokenizer};

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
}

const NAME: &str = "chat";

impl ChatTemplate {
    /// Compile `source`. `bos` and `eos` are the texts the template sees as `bos_token` and
    /// `eos_token`.
    pub fn new(source: &str, bos: &str, eos: &str) -> Result<Self> {
        let mut env = Environment::new();
        // Hugging Face renders chat templates with these whitespace settings.
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        // Templates are written for Python's Jinja and call str/list/dict methods.
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |message: String| -> std::result::Result<String, minijinja::Error> {
            Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, message))
        });
        env.add_template_owned(NAME, source.to_string())
            .map_err(|e| Error::Tokenizer(format!("the model's chat template does not compile: {e}")))?;
        Ok(Self {
            env,
            bos: bos.to_string(),
            eos: eos.to_string(),
        })
    }

    /// The template stored in the model, if it has one.
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Result<Option<Self>> {
        let Some(source) = tokenizer.chat_template() else {
            return Ok(None);
        };
        let text = |id: Option<TokenId>| id.and_then(|id| tokenizer.token_text(id)).unwrap_or("");
        Self::new(source, text(tokenizer.bos()), text(tokenizer.eos())).map(Some)
    }

    /// Render a conversation. With `add_generation_prompt` the result ends where the
    /// assistant's reply begins.
    ///
    /// The rendered text is meant to be tokenized with special-token parsing enabled, as the
    /// template writes control tokens out as text. That also means control tokens spelled out
    /// inside message contents are honoured, which is how other GGUF runtimes behave too.
    pub fn render(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> Result<String> {
        let template = self.env.get_template(NAME).expect("template was added in `new`");
        template
            .render(context! {
                messages => messages,
                add_generation_prompt => add_generation_prompt,
                bos_token => self.bos,
                eos_token => self.eos,
            })
            .map_err(|e| {
                // Template-raised errors (unsupported roles, wrong alternation, ...) are the
                // caller's input problem.
                let detail = e.detail().map(str::to_string).unwrap_or_else(|| e.to_string());
                Error::InvalidInput(format!("chat template: {detail}"))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHI4: &str = "{% for message in messages %}{% if message['role'] == 'system' and 'tools' in message and message['tools'] is not none %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|tool|>' + message['tools'] + '<|/tool|>' + '<|end|>' }}{% else %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' }}{% else %}{{ eos_token }}{% endif %}";

    #[test]
    fn renders_phi4_template() {
        let t = ChatTemplate::new(PHI4, "<|endoftext|>", "<|end|>").unwrap();
        let messages = [ChatMessage::new("system", "Be brief."), ChatMessage::new("user", "Hi")];
        assert_eq!(
            t.render(&messages, true).unwrap(),
            "<|system|>Be brief.<|end|><|user|>Hi<|end|><|assistant|>"
        );
        assert_eq!(t.render(&messages[1..], false).unwrap(), "<|user|>Hi<|end|><|end|>");
    }

    #[test]
    fn python_methods_and_block_trimming_work() {
        let src = "{% for m in messages %}\n  {% if m.role.startswith('u') %}\nU: {{ m.content.strip() }}\n  {% endif %}\n{% endfor %}\n{{ bos_token }}";
        let t = ChatTemplate::new(src, "<s>", "</s>").unwrap();
        let out = t.render(&[ChatMessage::new("user", "  hi  ")], true).unwrap();
        assert_eq!(out, "U: hi\n<s>");
    }

    #[test]
    fn template_errors_are_reported() {
        assert!(ChatTemplate::new("{% for %}", "", "").is_err());
        let t = ChatTemplate::new("{{ raise_exception('roles must alternate') }}", "", "").unwrap();
        let err = t.render(&[], true).unwrap_err().to_string();
        assert!(err.contains("roles must alternate"), "{err}");
    }
}
