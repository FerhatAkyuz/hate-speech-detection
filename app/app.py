"""Etkileşimli demo: metni sınıflandırır ve kelime katkılarını renklendirir.

Kullanım:
    pip install -e ".[demo,explain]"
    python app/app.py --model outputs/distilbert_kd          # transformer
    python app/app.py --model outputs/tfidf_logreg           # TF-IDF baseline
"""

from __future__ import annotations

import argparse

import gradio as gr

from hatespeech.predictor import load_predictor

EXAMPLES = [
    "i love spending time with my family on weekends",
    "you are such an idiot lol",
    "those people should go back to where they came from",
]


def build_demo(model_path: str) -> gr.Blocks:
    predictor = load_predictor(model_path)

    def analyze(text: str, method: str):
        if not text.strip():
            return {}, []
        res = predictor.predict([text])[0]
        highlights = []
        if res["tokens"]:
            scores = predictor.word_scores(res["tokens"], method)
            peak = max(abs(float(s)) for s in scores) or 1.0
            highlights = [(tok, float(s) / peak) for tok, s in zip(res["tokens"], scores, strict=True)]
        return res["probs"], highlights

    with gr.Blocks(title="Nefret Söylemi Tespiti") as demo:
        gr.Markdown(
            "## Açıklanabilir nefret söylemi tespiti\n"
            f"Model: `{model_path}` · Etiketler: {', '.join(predictor.scheme.names)}\n\n"
            "Kırmızı kelimeler toksik tahmine, mavi kelimeler normal tahmine katkı yapar. "
            "Bu bir araştırma prototipidir; tek başına moderasyon kararı vermek için kullanılmamalıdır."
        )
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(label="Metin (İngilizce)", lines=4)
                method = gr.Dropdown(list(predictor.methods), value="occlusion", label="Açıklama yöntemi")
                btn = gr.Button("Analiz et", variant="primary")
            with gr.Column():
                probs = gr.Label(label="Olasılıklar")
                words = gr.HighlightedText(label="Kelime katkıları", color_map=None, show_legend=False)
        btn.click(analyze, [text, method], [probs, words])
        gr.Examples(EXAMPLES, inputs=[text])
    return demo


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--share", action="store_true")
    args = p.parse_args()
    build_demo(args.model).launch(share=args.share)


if __name__ == "__main__":
    main()
