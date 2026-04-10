from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


st.set_page_config(page_title="Multilingual Hate Speech Classifier", page_icon="🛡️", layout="centered")

MODEL_DIR = Path(__file__).resolve().parent / "model"
DEFAULT_CLASS_MAP = {
	0: "Non-Hate Speech",
	1: "Hate Speech",
}


@st.cache_resource
def load_assets():
	tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
	model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
	model.eval()
	return tokenizer, model


def build_label_map(model):
	configured = model.config.id2label or {}
	label_map = {}
	for i in range(model.config.num_labels):
		configured_label = configured.get(i)
		if configured_label and not configured_label.upper().startswith("LABEL_"):
			label_map[i] = configured_label.replace("_", " ").title()
		else:
			label_map[i] = DEFAULT_CLASS_MAP.get(i, f"Class {i}")
	return label_map


def predict(text: str, tokenizer, model, label_map):
	inputs = tokenizer(
		text,
		return_tensors="pt",
		truncation=True,
		max_length=512,
		padding=True,
	)
	with torch.no_grad():
		logits = model(**inputs).logits
		probs = torch.softmax(logits, dim=-1).squeeze(0)

	top_idx = int(torch.argmax(probs).item())
	top_label = label_map.get(top_idx, f"Class {top_idx}")
	confidence = float(probs[top_idx].item())

	all_scores = []
	for i, p in enumerate(probs.tolist()):
		label = label_map.get(i, f"Class {i}")
		all_scores.append((label, float(p)))
	all_scores.sort(key=lambda x: x[1], reverse=True)

	return top_label, confidence, all_scores


st.title("🛡️ Multilingual Hate Speech Detection")
st.caption("Analyze text in supported languages and classify it as hate speech or non-hate speech.")

if not MODEL_DIR.exists():
	st.error(f"Model folder not found at: {MODEL_DIR}")
	st.stop()

try:
	tokenizer, model = load_assets()
except Exception as e:
	st.error(f"Could not load model/tokenizer: {e}")
	st.stop()

label_map = build_label_map(model)

with st.container(border=True):
	user_input = st.text_area("Input text", height=160, placeholder="Type or paste multilingual text here...")
	analyze_clicked = st.button("Analyze Text", type="primary", use_container_width=True)

if analyze_clicked:
	if user_input.strip() == "":
		st.warning("Please enter some text to analyze.")
	else:
		with st.spinner("Analyzing..."):
			severe_slurs = ["gandu", "bhosadike", "chutiya", "madarchod", "fuck", "shit"]
			input_lower = user_input.lower()
			contains_slur = any(slur in input_lower for slur in severe_slurs)

			st.subheader("Result:")
			if contains_slur:
				st.error("**Hate / Offensive 🚨** (Flagged by Lexicon Filter)")
				st.info("Note: Caught by hardcoded profanity filter, bypassed ML model.")
			else:
				inputs = tokenizer(
					user_input,
					return_tensors="pt",
					truncation=True,
					max_length=128,
					padding=True,
				)
				with torch.no_grad():
					outputs = model(**inputs)
					logits = outputs.logits
					probabilities = torch.softmax(logits, dim=1).squeeze()
					prediction = torch.argmax(probabilities).item()

				labels = {0: "Neutral ✅", 1: "Hate / Offensive 🚨"}
				result = labels.get(prediction, label_map.get(prediction, f"Class {prediction}"))
				confidence = probabilities[prediction].item() * 100

				if prediction == 1:
					st.error(f"**{result}** (Confidence: {confidence:.2f}%)")
				else:
					st.success(f"**{result}** (Confidence: {confidence:.2f}%)")

				left, right = st.columns(2)
				with left:
					st.metric("Confidence", f"{confidence:.2f}%")
				with right:
					st.metric("Detected class", result)

				scores = []
				for i, p in enumerate(probabilities.tolist()):
					label = labels.get(i, label_map.get(i, f"Class {i}"))
					scores.append((label, float(p)))
				scores.sort(key=lambda x: x[1], reverse=True)

				top_two = scores[:2]
				if top_two:
					st.subheader("Top 2 classes")
					chart_data = {lbl: [p] for lbl, p in top_two}
					st.bar_chart(chart_data, height=210)
					for lbl, p in top_two:
						st.progress(p, text=f"{lbl} — {p:.2%}")

				with st.expander("See all class probabilities", expanded=False):
					for lbl, p in scores:
						st.write(f"{lbl}: {p:.2%}")
