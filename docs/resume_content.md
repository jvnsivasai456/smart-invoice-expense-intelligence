# Resume & Profile Content

Tailored resume bullets, LinkedIn project highlights, and verbal interview pitches for the **Smart Invoice & Expense Intelligence System**, derived exclusively from real, measured system benchmarks.

---

## 1. 3-Bullet Resume Entry

**Format:** `Action Verb + What was built/engineered + Technologies used + Measured outcome/metric`

- **Architected** an end-to-end document intelligence pipeline in Python using OpenCV, PyTesseract, and NLTK, engineering adaptive thresholding, bilateral denoising, and minAreaRect deskewing that boosted OCR word accuracy from **69.75% to 91.69% (+21.94%)** and achieved **95.45% vendor** and **100% date/total** structured extraction accuracy.
- **Engineered** an automated accounting intelligence engine integrating a Scikit-Learn TF-IDF + Logistic Regression expense classifier (**1.0000 macro F1** across 5 categories) with SciPy statistical auditing, identifying high-risk spending anomalies via dual Z-score and Tukey IQR thresholds alongside Kruskal-Wallis hypothesis testing ($H = 15.30, p = 0.0041$).
- **Optimized** system storage and retrieval algorithms with custom data structures—including an $O(1)$ Hash Map duplicate detector delivering **100% precision/recall** at a **39.7x speedup** over pairwise scans, a Prefix Trie for $O(L)$ vendor autocomplete, and a streaming Min-Heap—yielding an end-to-end pipeline throughput of **0.996 seconds per receipt**.

---

## 2. One-Line Project Summary (LinkedIn / Headline)

> **Smart Invoice & Expense Intelligence System:** Built an end-to-end Python OCR, NLP, and ML accounting pipeline that boosts OCR word accuracy by +21.9%, classifies expenses with 1.00 F1 score, detects statistical anomalies via SciPy, and serves real-time insights through a Streamlit dashboard and conversational chatbot at <1s/receipt throughput.

*Alternative shorter variant (for LinkedIn Projects section bullet):*
> Built an automated invoice intelligence platform using OpenCV, Tesseract OCR, NLTK, and Scikit-learn, boosting OCR accuracy by +21.9% and automating extraction, duplicate detection, and anomaly auditing at 0.99s per receipt.

---

## 3. 30-Second Verbal Pitch (Elevator / Recruiter Screen)

> *"I built the Smart Invoice & Expense Intelligence System to solve the manual bottlenecks and fraud blindspots in enterprise accounts payable. The system takes raw receipt images—even those with skew, perspective distortion, or shadow noise—and passes them through an OpenCV preprocessing pipeline that lifts Tesseract word accuracy from under 70% to nearly 92%. From there, a hybrid NLTK and regex rule engine parses out line items, totals, and merchants with over 95% accuracy, while a Scikit-learn TF-IDF classifier categorizes expenses and SciPy statistical algorithms flag outliers using Z-scores and Tukey's IQR fences. Everything is indexed in SQLite using custom data structures like an $O(1)$ duplicate detector and exposed via an interactive Streamlit dashboard and natural-language chatbot, processing complete receipts in under one second end-to-end."*

---

## 4. Honest Framing of Weak & Synthetic Metrics (Interview Defensibility)

In technical interviews, seasoned hiring managers respect candidates who proactively acknowledge data constraints and discuss production nuances:

| Metric | Measured Number | Why It's Nuanced / Potentially "Too Good" | Honest Interview Framing |
| :--- | :---: | :--- | :--- |
| **Classifier F1 Score** | `1.0000` (100%) | Measured on a synthetic 300-sample corpus with clean class separation (e.g. airline receipts vs. coffee shops). In the real world, fuzzy or cross-category items (e.g., buying snacks at a gas station vs. a grocery store) create class ambiguity. | *"Our classifier achieved 1.00 macro F1 across 5 categories in cross-validation; however, because this was evaluated on a controlled synthetic corpus with distinct merchant domains, real-world noise would introduce ambiguity. To mitigate that in production, I built confidence thresholding into `predict.py` that routes predictions with $< 40\%$ confidence to a human review queue."* |
| **Line-Item Extraction** | `100.00%` | Synthetic templates formatted line items with standard columns (`Qty`, `Description`, `Total`). | *"The regex and NLTK extraction engine achieved 100% F1 on line items on our synthetic test receipts because standard tabular delimiters were present. On handwritten or complex multi-column commercial invoices, a heuristic regex engine faces edge cases, which is why future iterations should integrate a token-classification model like LayoutLMv3."* |
| **Min-Heap Speedup** | `0.76x` (Slower than Timsort) | Interpreted Python `heapq` calls had more loop overhead than Python's built-in C-optimized `list.sort()` (Timsort) on 50,000 items in memory. | *"In our benchmark of 50,000 items, Python's C-implemented Timsort edged out the min-heap in raw wall-clock time due to Python interpreter overhead. However, the min-heap maintains a strict $O(K)$ space bound, making it the superior architectural choice when streaming millions of transactions from disk without blowing out system RAM."* |
| **OCR Word Accuracy** | `91.69%` | A solid jump from 69.75% (+21.94%), but ~8% of words still have minor OCR artifacts. | *"While OpenCV preprocessing boosted word accuracy by nearly 22 points, 8% of words still suffer from minor character substitutions under heavy skew. To prevent these from breaking downstream storage, we implemented fuzzy vendor matching via Levenshtein-based sequence matching and strict regex fallback rules for currency amounts."* |
