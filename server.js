require('dotenv').config();
const express = require('express');
const cors = require('cors');
const Anthropic = require('@anthropic-ai/sdk');
const path = require('path');

const app = express();
const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

// POST /api/analyze
// Accepts { prompt: string }, returns { questions: [{ id, question, placeholder }] }
app.post('/api/analyze', async (req, res) => {
  const { prompt } = req.body;
  if (!prompt || typeof prompt !== 'string' || !prompt.trim()) {
    return res.status(400).json({ error: 'prompt is required' });
  }

  try {
    const response = await client.messages.create({
      model: 'claude-opus-4-6',
      max_tokens: 4096,
      thinking: { type: 'enabled', budget_tokens: 2000 },
      system: `You are an expert prompt engineer. Your job is to analyze a user's rough prompt and identify the most important missing information needed to refine it into a precise, effective AI prompt. Generate 1 to 3 focused questions — use fewer questions if the prompt is clear enough, more if it is very vague. Be concise — each question should be answerable in 1-3 sentences.`,
      messages: [
        {
          role: 'user',
          content: `Analyze this rough prompt and generate 1 to 3 clarifying questions:\n\n"${prompt}"\n\nRespond with a JSON object in this exact format:\n{\n  "questions": [\n    {\n      "id": "q1",\n      "question": "Your first question here?",\n      "placeholder": "e.g., a helpful hint..."\n    },\n    {\n      "id": "q2",\n      "question": "Your second question here (if needed)?",\n      "placeholder": "e.g., a helpful hint..."\n    }\n  ]\n}\n\nGenerate between 1 and 3 questions based on how much clarification is needed. Return only valid JSON.`
        }
      ]
    });

    // Extract text content from response (skip thinking blocks)
    let jsonText = '';
    for (const block of response.content) {
      if (block.type === 'text') {
        jsonText = block.text;
        break;
      }
    }

    // Strip markdown code fences if present
    jsonText = jsonText.replace(/^```(?:json)?\s*/i, '').replace(/\s*```\s*$/, '').trim();

    let parsed;
    try {
      parsed = JSON.parse(jsonText);
    } catch (e) {
      // Try to extract JSON from the text
      const match = jsonText.match(/\{[\s\S]*\}/);
      if (match) {
        parsed = JSON.parse(match[0]);
      } else {
        throw new Error('Failed to parse Claude response as JSON');
      }
    }

    res.json(parsed);
  } catch (err) {
    console.error('Error in /api/analyze:', err);
    res.status(500).json({ error: err.message || 'Internal server error' });
  }
});

// POST /api/refine — SSE streaming endpoint
// Accepts { originalPrompt, questions: [{id, question}], answers: [{id, answer}] }
app.post('/api/refine', async (req, res) => {
  const { originalPrompt, questions, answers } = req.body;
  if (!originalPrompt || !questions || !answers) {
    return res.status(400).json({ error: 'originalPrompt, questions, and answers are required' });
  }

  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders();

  const qaSection = questions
    .map((q) => {
      const answer = answers.find((a) => a.id === q.id);
      return `Q: ${q.question}\nA: ${answer ? answer.answer || '(not answered)' : '(not answered)'}`;
    })
    .join('\n\n');

  const userMessage = `Original prompt: "${originalPrompt}"\n\nClarifying Q&A:\n${qaSection}\n\nNow produce the refined, optimized prompt.`;

  try {
    const stream = await client.messages.stream({
      model: 'claude-opus-4-6',
      max_tokens: 8192,
      thinking: { type: 'enabled', budget_tokens: 3000 },
      system: `You are an expert prompt engineer specializing in crafting precise, effective prompts for AI systems. Using the user's original intent and their answers to clarifying questions, produce a single refined prompt that is: clear and unambiguous, includes all relevant context and constraints, specifies the desired output format and tone, and is optimized for AI comprehension. Output only the refined prompt — no explanation, no preamble.`,
      messages: [{ role: 'user', content: userMessage }]
    });

    for await (const event of stream) {
      if (
        event.type === 'content_block_delta' &&
        event.delta.type === 'text_delta'
      ) {
        const text = event.delta.text;
        // Escape newlines for SSE
        const escaped = text.replace(/\n/g, '\\n');
        res.write(`data: ${escaped}\n\n`);
      }
    }

    await stream.finalMessage();
    res.write('data: [DONE]\n\n');
    res.end();
  } catch (err) {
    console.error('Error in /api/refine:', err);
    res.write(`data: [ERROR] ${err.message}\n\n`);
    res.end();
  }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`Prompt Improver running at http://localhost:${PORT}`);
});

module.exports = app;
