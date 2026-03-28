# Lecture 5 Word Embedding — 單選題測驗

> COMP7045 Natural Language Processing & Large Language Model — HKBU
> 共 20 題，每題 1 分

---

### Q1. One-hot Vector 嘅特性

以下關於 one-hot vector 嘅描述，邊個係**正確**嘅？

- A) One-hot vector 嘅維度等於 context window 嘅大細
- B) 任何兩個唔同詞語嘅 one-hot vector 嘅 cosine similarity 都係 0
- C) One-hot vector 係 dense representation
- D) One-hot vector 可以直接反映兩個詞語嘅語義相似度

<details>
<summary>答案</summary>

**B**

One-hot vector 嘅維度等於詞彙表大細（唔係 context window），而且係 sparse representation（得一個 1，其餘全部 0）。任何兩個唔同詞語嘅 one-hot vector 都係正交嘅，dot product = 0，所以 cosine similarity = 0，無法反映語義相似度。
</details>

---

### Q2. WordNet 嘅局限

以下邊個**唔係** WordNet 嘅問題？

- A) 缺乏語境上嘅微妙差異 (missing nuance)
- B) 需要大量人力維護
- C) 訓練時間太長
- D) 跟唔上新詞語同新用法

<details>
<summary>答案</summary>

**C**

WordNet 係一個人手建立嘅 lexical database，唔涉及模型訓練，所以「訓練時間太長」唔係佢嘅問題。佢嘅真正問題包括：缺乏語境微妙差異、需要人力維護、無法跟上新詞語。
</details>

---

### Q3. 分佈語義假設 (Distributional Hypothesis)

分佈語義假設嘅核心思想係：

- A) 詞語嘅意思由佢嘅詞根 (root) 決定
- B) 詞語嘅意思由佢出現嘅語法結構決定
- C) 詞語嘅意思由佢周圍經常出現嘅詞語決定
- D) 詞語嘅意思由人手定義嘅字典義項決定

<details>
<summary>答案</summary>

**C**

分佈語義假設 (Distributional Hypothesis) 認為：出現喺相似語境 (context) 入面嘅詞語傾向有相似嘅意思。即 "You shall know a word by the company it keeps" (J.R. Firth)。
</details>

---

### Q4. Term-Document Matrix

喺 term-document matrix 入面，行 (rows) 同列 (columns) 分別代表咩？

- A) 行代表文檔，列代表詞語
- B) 行代表詞語，列代表文檔
- C) 行同列都代表詞語
- D) 行同列都代表文檔

<details>
<summary>答案</summary>

**B**

Term-document matrix 嘅每一行代表詞彙表入面嘅一個詞語，每一列代表一篇文檔。矩陣嘅維度係 $|V| \times D$，其中 $|V|$ 係詞彙表大細，$D$ 係文檔數目。
</details>

---

### Q5. Term-Term Matrix

Term-term matrix（又叫 word-word matrix）同 term-document matrix 嘅主要分別係：

- A) Term-term matrix 嘅列代表詞語而唔係文檔
- B) Term-term matrix 用 TF-IDF 加權
- C) Term-term matrix 嘅維度更小
- D) Term-term matrix 唔需要 co-occurrence 信息

<details>
<summary>答案</summary>

**A**

Term-term matrix 嘅行同列都代表詞語，記錄兩個詞語喺 context window 內共同出現嘅次數，維度係 $|V| \times |V|$。而 term-document matrix 嘅列代表文檔。
</details>

---

### Q6. TF-IDF 公式

TF-IDF 入面嘅 IDF 部分 $\log(N / df_t)$ 嘅作用係：

- A) 增加高頻詞語嘅權重
- B) 降低喺多數文檔都出現嘅詞語嘅權重
- C) 計算詞語嘅出現次數
- D) 標準化向量長度

<details>
<summary>答案</summary>

**B**

IDF (Inverse Document Frequency) 等於 $\log(N / df_t)$。當一個詞語喺好多文檔都出現時（$df_t$ 大），IDF 值會好細，從而降低呢類常見但缺乏辨別力嘅詞語嘅權重。
</details>

---

### Q7. TF-IDF 計算

假設語料庫有 1,000 篇文檔。詞語 "neural" 出現喺 10 篇文檔中，喺某篇文檔出現 4 次。佢嘅 TF-IDF 值（用 $\log_{10}$）最接近：

- A) 2.0
- B) 3.16
- C) 4.60
- D) 10.0

<details>
<summary>答案</summary>

**B**

$$
w = (1 + \log_{10}(4)) \times \log_{10}(1000 / 10) = (1 + 0.602) \times \log_{10}(100) = 1.602 \times 2 = 3.204
$$

最接近 **3.16**（選項 B）。
</details>

---

### Q8. Word2Vec 嘅核心思想

Word2Vec 用咩方式嚟學習 word embeddings？

- A) 直接統計詞語嘅共現頻率
- B) 用人手標註嘅同義詞資料庫
- C) 訓練一個二元分類器預測詞語係咪出現喺 target word 附近
- D) 用 PCA 對 co-occurrence matrix 做降維

<details>
<summary>答案</summary>

**C**

Word2Vec 訓練一個 binary classifier 去預測一個詞語係咪大機會出現喺 target word 附近（self-supervised learning）。佢唔直接統計共現頻率（count-based），亦唔需要人手標註。學到嘅 classifier weights 就係最終嘅 word embeddings。
</details>

---

### Q9. Dense vs Sparse Vectors

以下邊個**唔係** dense vectors 比 sparse vectors 好嘅原因？

- A) 做 ML feature 時只需學少量 weights
- B) 參數少啲，泛化能力更好
- C) 可以直接計算精確嘅共現頻率
- D) 更好咁捕捉同義詞關係

<details>
<summary>答案</summary>

**C**

Dense vectors 嘅優勢在於：(A) 參數少使得 classifier 更容易學習；(B) 減少 overfitting；(D) 可以將 "car" 同 "automobile" 映射到接近嘅位置。但 dense vectors 唔保留原始共現頻率，所以 C 唔係佢嘅優勢。
</details>

---

### Q10. Skip-gram vs CBOW

以下邊個正確描述咗 Skip-gram 同 CBOW 嘅分別？

- A) Skip-gram 用 context words 預測 target word；CBOW 用 target word 預測 context words
- B) Skip-gram 用 target word 預測 context words；CBOW 用 context words 預測 target word
- C) Skip-gram 只用 forward context；CBOW 用 bidirectional context
- D) Skip-gram 係 count-based 方法；CBOW 係 prediction-based 方法

<details>
<summary>答案</summary>

**B**

Skip-gram (SG) 用一個 target word 去預測佢周圍嘅 context words。CBOW (Continuous Bag of Words) 用一個 window 嘅 context words 去預測中間嘅 target word。兩者都係 prediction-based 方法，都用 bidirectional context。
</details>

---

### Q11. Skip-gram 訓練數據

喺 Skip-gram 中，句子 "I love NLP" 用 window size = ±1。以 "love" 做 target word，positive pairs 係：

- A) (love, I) 同 (love, NLP)
- B) (I, love) 同 (NLP, love)
- C) (love, I)、(love, NLP) 同 (love, love)
- D) 只有 (love, NLP)

<details>
<summary>答案</summary>

**A**

Window size = ±1 代表 target word 左右各 1 個詞語。"love" 嘅左邊係 "I"，右邊係 "NLP"，所以 positive pairs 係 (love, I) 同 (love, NLP)。注意 Skip-gram 嘅 pair 格式係 (target, context)。
</details>

---

### Q12. Skip-gram Embedding Matrices

Skip-gram 學到嘅兩組 embedding matrices 係：

- A) Input matrix 同 Output matrix
- B) Target embedding matrix W 同 Context embedding matrix C
- C) Forward matrix 同 Backward matrix
- D) Encoder matrix 同 Decoder matrix

<details>
<summary>答案</summary>

**B**

Skip-gram 學到 Target embedding matrix **W** 同 Context embedding matrix **C**。最終表示每個詞語嘅常見做法係將兩者加埋：$W[i] + C[i]$。
</details>

---

### Q13. Cosine Similarity

兩個向量 $\mathbf{a} = [1, 1, 0]$ 同 $\mathbf{b} = [0, 1, 1]$ 嘅 cosine similarity 係幾多？

- A) 0
- B) 0.5
- C) 0.707
- D) 1.0

<details>
<summary>答案</summary>

**B**

$$
\cos(\theta) = \frac{0 + 1 + 0}{\sqrt{1+1+0} \times \sqrt{0+1+1}} = \frac{1}{\sqrt{2} \times \sqrt{2}} = \frac{1}{2} = 0.5
$$

</details>

---

### Q14. Word Analogy

Word embedding 入面經典嘅 analogy 例子 "king - man + woman ≈ queen" 說明咗：

- A) 詞語嘅 one-hot vector 可以做算術運算
- B) 向量空間入面嘅偏移 (offset) 可以捕捉語義關係
- C) 所有詞語嘅向量長度都一樣
- D) Word2Vec 只適合處理性別相關嘅詞語

<details>
<summary>答案</summary>

**B**

呢個 analogy 例子說明向量空間入面，相同類型嘅語義關係（如性別關係）表現為相似嘅方向同距離。"king" 到 "man" 嘅向量偏移同 "queen" 到 "woman" 嘅偏移大致相同，所以 $\vec{king} - \vec{man} + \vec{woman} \approx \vec{queen}$。
</details>

---

### Q15. First-order vs Second-order Co-occurrence

以下邊個係 second-order co-occurrence 嘅例子？

- A) "wrote" 同 "book" 經常相鄰出現
- B) "wrote" 同 "said" 有相似嘅 context words
- C) "cat" 同 "mat" 喺 "The cat sat on the mat" 入面一齊出現
- D) "bank" 同 "river" 出現喺同一句

<details>
<summary>答案</summary>

**B**

Second-order co-occurrence 係指兩個詞語有相似嘅鄰居（context words），雖然佢哋未必直接一齊出現。"wrote" 同 "said" 都經常喺人名同引述內容附近出現，所以佢哋有 second-order co-occurrence。A、C、D 都係 first-order co-occurrence（直接相鄰或同句出現）。
</details>

---

### Q16. GloVe 嘅核心思想

GloVe 利用咩信息嚟學習 word vectors？

- A) 詞語嘅字母組成 (character composition)
- B) 共現概率嘅比率 (ratios of co-occurrence probabilities)
- C) 語法分析樹 (parse trees)
- D) 人手標註嘅語義標記

<details>
<summary>答案</summary>

**B**

GloVe 嘅核心思想係：共現概率嘅比率 (ratios of co-occurrence probabilities) 可以編碼詞語嘅意思。佢通過建立全局共現矩陣，計算 $P(j|i)$，然後用一個目標函數去學習能夠重現呢啲比率嘅 word vectors。
</details>

---

### Q17. GloVe 加權函數

GloVe 嘅加權函數 $f(x)$ 喺 $x \geq x_{max}$ 時嘅值係：

- A) 0
- B) $x_{max}$
- C) 1
- D) $(x / x_{max})^\alpha$

<details>
<summary>答案</summary>

**C**

GloVe 嘅加權函數定義為：當 $x < x_{max}$ 時 $f(x) = (x/x_{max})^\alpha$，當 $x \geq x_{max}$ 時 $f(x) = 1$。呢個設計確保好頻繁嘅共現唔會主導訓練。
</details>

---

### Q18. Word2Vec / GloVe 嘅局限

Word2Vec 同 GloVe 共同嘅主要局限係：

- A) 訓練速度太慢
- B) 每個詞語只有一個固定向量，無法處理多義詞
- C) 唔可以用 cosine similarity 比較詞語
- D) 只可以處理英文

<details>
<summary>答案</summary>

**B**

Word2Vec 同 GloVe 為每個詞語（word type）只學一個固定嘅向量。對於多義詞 (polysemous words) 如 "bank"（銀行 / 河岸），一個向量無法區分唔同語境下嘅唔同意思。呢個問題由 contextualized embeddings（如 ELMo）嚟解決。
</details>

---

### Q19. ELMo 嘅架構

ELMo 用嘅語言模型架構係：

- A) 單向 RNN (Unidirectional RNN)
- B) 深層雙向 LSTM (Deep Bidirectional LSTM)
- C) Transformer
- D) Convolutional Neural Network

<details>
<summary>答案</summary>

**B**

ELMo (Embeddings from Language Models) 用深層嘅雙向 LSTM (Bidirectional LSTM) 語言模型，包含 forward LM 同 backward LM。佢用各層 LSTM 嘅 hidden states 嚟計算 contextualized word representations。
</details>

---

### Q20. ELMo 嘅 Task-specific Combination

ELMo 對各層 LSTM hidden states 做嘅 task-specific combination 包含邊兩個可學習參數？

- A) Learning rate 同 batch size
- B) $\gamma^{task}$（整體 scaling factor）同 $s^{task}$（各層 softmax-normalized 權重）
- C) Embedding dimension 同 vocabulary size
- D) Window size 同 number of negative samples

<details>
<summary>答案</summary>

**B**

ELMo 嘅 task-specific combination 有兩個可學習參數：$\gamma^{task}$ 控制 ELMo representation 對某個任務嘅整體有用程度（overall scaling），$s^{task}$ 係 softmax-normalized 嘅權重向量，用嚟決定各層 LSTM hidden states 嘅相對重要性。
</details>

---

## 測驗答案速查表

| 題號 | 答案 | 題號 | 答案 |
|------|------|------|------|
| Q1   | B    | Q11  | A    |
| Q2   | C    | Q12  | B    |
| Q3   | C    | Q13  | B    |
| Q4   | B    | Q14  | B    |
| Q5   | A    | Q15  | B    |
| Q6   | B    | Q16  | B    |
| Q7   | B    | Q17  | C    |
| Q8   | C    | Q18  | B    |
| Q9   | C    | Q19  | B    |
| Q10  | B    | Q20  | B    |
