"""Generate the sample PDF notes in data/ (multi-page PDFs with real page numbers).

Run once:  python scripts/make_sample_pdfs.py
"""

from pathlib import Path

import pymupdf as fitz

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CSS = """
body { font-family: sans-serif; font-size: 11pt; line-height: 1.4; }
h1 { font-size: 20pt; margin-bottom: 6pt; }
h2 { font-size: 14pt; margin-top: 14pt; }
p, li { text-align: justify; }
"""

LLM_FUNDAMENTALS = """
<h1>Large Language Models - Fundamentals</h1>
<p><i>Personal study notes</i></p>

<h2>Chapter 1: What is a Large Language Model?</h2>
<p>A Large Language Model (LLM) is a neural network trained on huge amounts of text to predict the
next token in a sequence. By repeatedly predicting the next token, it can write text, answer questions,
summarize documents, translate languages and write code. "Large" refers both to the number of parameters
(from a few billion to hundreds of billions) and to the size of the training data (trillions of tokens).</p>
<p>Examples of LLMs include GPT-4, Llama 3, Mistral 7B, Gemma and Falcon. Some are closed and only
available through an API, while open-weight models can be downloaded and run locally with tools such as
Ollama or Hugging Face Transformers.</p>
<p>Main ideas of this chapter:</p>
<ul>
<li>An LLM is fundamentally a next-token predictor.</li>
<li>Abilities such as reasoning and summarizing emerge from scale and training data.</li>
<li>Models can be closed (API only) or open-weight (run locally).</li>
</ul>

<h2>Chapter 2: Tokens and Tokenization</h2>
<p>LLMs do not read characters or whole words. Text is first split into tokens, which are frequent
pieces of words. A common rule of thumb for English is that one token is about four characters,
or roughly three quarters of a word. The word "unbelievable" might become "un", "believ" and "able".</p>
<p>Most modern models use subword algorithms such as Byte-Pair Encoding (BPE) or SentencePiece. These
keep the vocabulary to a manageable size (typically 32,000 to 128,000 tokens) while still being able to
represent any text, including rare words and code.</p>
<p>The context window is the maximum number of tokens a model can process at once, covering both the
prompt and the generated answer. Older models had 2,048 or 4,096 tokens; recent models offer 128,000 tokens
or more. Anything outside the context window is invisible to the model, which is one reason why
Retrieval-Augmented Generation (RAG) is useful: it puts only the most relevant text into the window.</p>

<h2>Chapter 3: The Transformer Architecture</h2>
<p>Almost all modern LLMs are based on the Transformer architecture, introduced in the 2017 paper
"Attention Is All You Need". Before Transformers, recurrent neural networks (RNNs and LSTMs) processed
text one word at a time, which was slow and made it hard to remember information from far back in a sentence.</p>
<p>The key innovation of the Transformer is self-attention. For every token, self-attention computes how
much it should "pay attention" to every other token in the sequence. Each token produces three vectors:
a query, a key and a value. The attention score between two tokens is the dot product of one token's query
with the other token's key; these scores are normalized with a softmax and used to take a weighted average
of the value vectors. This lets the model link a pronoun like "it" to the noun it refers to, even many words away.</p>
<p>Multi-head attention runs several attention operations in parallel, so different heads can focus on
different relationships (syntax, meaning, position). Because attention by itself ignores word order,
positional encodings are added to the token embeddings so the model knows where each token sits.</p>
<p>A Transformer block combines multi-head attention with a feed-forward network, residual connections and
layer normalization. Models stack dozens of these blocks. There are three main families:</p>
<ul>
<li>Encoder-only (for example BERT): good at understanding text, used for classification and embeddings.</li>
<li>Decoder-only (for example GPT, Llama, Mistral): generate text one token at a time; this is the design of most chat LLMs.</li>
<li>Encoder-decoder (for example T5): map an input sequence to an output sequence, as in translation.</li>
</ul>
<p>Main ideas of this chapter: Transformers replaced RNNs because self-attention processes all tokens in
parallel and captures long-range relationships; multi-head attention and positional encodings are the
other essential ingredients.</p>

<h2>Chapter 4: Training and Fine-Tuning</h2>
<p>LLMs are built in stages. Pre-training teaches the model general language knowledge by predicting the
next token over a massive text corpus. This is by far the most expensive stage, needing thousands of GPUs
for weeks or months.</p>
<p>A pre-trained model is good at continuing text but not at following instructions. Instruction tuning
(supervised fine-tuning) trains it on examples of instructions paired with good answers. Then alignment
methods such as Reinforcement Learning from Human Feedback (RLHF) or Direct Preference Optimization (DPO)
teach the model which answers people prefer: helpful, honest and harmless ones.</p>
<p>Fine-tuning adapts a model to a specific task or domain. Full fine-tuning updates every parameter and is
expensive. Parameter-efficient fine-tuning (PEFT) methods such as LoRA freeze the original weights and train
small extra matrices instead, cutting memory requirements dramatically. QLoRA combines LoRA with 4-bit
quantization so that a 7B model can be fine-tuned on a single consumer GPU.</p>
<p>Fine-tuning versus RAG: fine-tuning changes how a model behaves (style, format, skills), while RAG
changes what the model knows at answer time by supplying documents. For keeping knowledge up to date,
RAG is usually cheaper and easier.</p>

<h2>Chapter 5: Limitations of LLMs</h2>
<p>Hallucination: LLMs can produce fluent, confident statements that are false. The model generates
likely-sounding text, not verified facts. Grounding the answer in retrieved documents and asking the
model to say "I don't know" when the context is insufficient reduces hallucinations.</p>
<p>Knowledge cutoff: a model only knows what was in its training data, so it is unaware of later events
and of private documents such as company files or personal notes.</p>
<p>Context limits and cost: long prompts are slower and more expensive, and models can overlook
information in the middle of very long contexts.</p>
<p>Bias and safety: models can reflect biases present in their training data, and need safeguards
before being used in sensitive applications.</p>
<p>Many of these limitations, especially hallucination and knowledge cutoff, are the main motivation for
Retrieval-Augmented Generation.</p>
"""

RAG_EXPLAINED = """
<h1>Retrieval-Augmented Generation (RAG)</h1>
<p><i>Personal study notes</i></p>

<h2>Chapter 1: The Idea Behind RAG</h2>
<p>Retrieval-Augmented Generation combines a search step with a language model. Instead of relying only on
what the LLM memorized during training, the system first retrieves relevant passages from a knowledge base
and then asks the LLM to answer using those passages. In short: retrieve first, then generate.</p>
<p>Benefits of RAG:</p>
<ul>
<li>Answers are grounded in real documents, which reduces hallucinations.</li>
<li>The knowledge base can be updated at any time without retraining the model.</li>
<li>Private data (notes, company documents) can be used without sending it into model training.</li>
<li>Answers can cite their sources, which makes them easier to verify.</li>
</ul>

<h2>Chapter 2: The RAG Pipeline</h2>
<p>A RAG system has two phases. The indexing phase runs once (or whenever documents change):</p>
<ul>
<li>Load: read documents such as PDFs, text files or web pages and extract their text.</li>
<li>Split: cut the text into chunks of a few hundred to a thousand characters, with some overlap so ideas
are not cut in half.</li>
<li>Embed: convert each chunk into a vector with an embedding model.</li>
<li>Store: save the vectors, the chunk text and metadata in a vector database.</li>
</ul>
<p>The query phase runs for every question:</p>
<ul>
<li>Retrieve: embed the question with the same model and find the top-k most similar chunks.</li>
<li>Augment: insert those chunks into a prompt together with the question.</li>
<li>Generate: the LLM writes an answer based on the provided context.</li>
</ul>

<h2>Chapter 3: Chunking Strategies</h2>
<p>Chunking has a large effect on answer quality. Fixed-size chunking splits text every N characters; it is
simple but may cut sentences. Recursive character splitting tries to split on paragraphs first, then
sentences, then words, so chunks stay coherent; it is the default in LangChain. Semantic chunking groups
sentences whose embeddings are similar. Document-aware chunking follows the structure of the source,
such as headings in Markdown or sections in a PDF.</p>
<p>Chunk overlap (for example 10 to 20 percent of the chunk size) repeats a little text between neighbouring
chunks so that information on a boundary is not lost.</p>

<h2>Chapter 4: Improving Retrieval</h2>
<p>Choosing top-k: retrieving too few chunks may miss the answer; too many adds noise and uses up the context
window. Values between 3 and 6 are common.</p>
<p>Re-ranking: retrieve a larger set (for example 20 chunks) quickly, then use a more accurate cross-encoder
model to re-rank them and keep the best few.</p>
<p>Query rewriting: in a conversation, follow-up questions often depend on earlier messages. Rewriting the
follow-up into a standalone question before retrieval makes the search much more accurate.</p>
<p>Maximal Marginal Relevance (MMR) selects chunks that are relevant but also different from each other,
avoiding several near-duplicate chunks.</p>

<h2>Chapter 5: Evaluating a RAG System</h2>
<p>A RAG system can fail in the retrieval step (the right chunk was not found) or in the generation step
(the right chunk was found but the answer is wrong). Evaluate them separately.</p>
<ul>
<li>Retrieval metrics: recall at k (is the relevant chunk among the top k?) and precision.</li>
<li>Faithfulness: is every claim in the answer supported by the retrieved context?</li>
<li>Answer relevance: does the answer actually address the question?</li>
</ul>
<p>Frameworks such as RAGAS automate these metrics, but a small hand-made set of test questions with
expected answers is already very valuable.</p>
"""


def build_pdf(html: str, out_path: Path) -> None:
    """Render HTML into a paginated A4 PDF using PyMuPDF's Story API."""
    story = fitz.Story(html=html, user_css=CSS)
    writer = fitz.DocumentWriter(str(out_path))
    page_rect = fitz.paper_rect("a4")
    content_rect = page_rect + (54, 54, -54, -54)  # 0.75 inch margins

    more = True
    while more:
        device = writer.begin_page(page_rect)
        more, _ = story.place(content_rect)
        story.draw(device)
        writer.end_page()
    writer.close()
    print(f"Wrote {out_path.relative_to(DATA_DIR.parent)} ({fitz.open(out_path).page_count} pages)")


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    build_pdf(LLM_FUNDAMENTALS, DATA_DIR / "llm_fundamentals.pdf")
    build_pdf(RAG_EXPLAINED, DATA_DIR / "rag_explained.pdf")
