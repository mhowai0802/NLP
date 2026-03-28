# Lecture 5 Word Embedding 學習筆記

> COMP7045 Natural Language Processing & Large Language Model — HKBU

---

## 概念：詞語語義 (Word Semantics)

### 解釋
喺 NLP 入面，我哋需要一種方法去表示每個詞語嘅「意思」。傳統做法係用 **one-hot vector** 嚟表示詞語——即係一個好長嘅向量，得一個位置係 1，其餘全部係 0。向量嘅維度等於詞彙表嘅大細（可能有 500,000+）。但係呢種做法有個大問題：任何兩個唔同詞語嘅 one-hot vector 都係**正交** (orthogonal) 嘅，即係佢哋嘅 dot product 係 0，完全捕捉唔到詞語之間嘅相似度。

另一個傳統做法係用 **WordNet** 呢類人手建立嘅同義詞資料庫，但佢有好多局限：缺乏語境上嘅微妙差異、跟唔上新詞語、需要大量人力維護。

### 例子
假設你喺 Google 搜索「Camelia motel」，你都希望搵到含有「Camelia hotel」嘅結果，因為 motel 同 hotel 意思好接近。但係如果用 one-hot vector：

- motel = [0 0 0 0 0 0 0 0 0 0 1 0 0 0 0]
- hotel = [0 0 0 0 0 0 0 1 0 0 0 0 0 0 0]

呢兩個向量嘅 dot product 係 0，搜索引擎根本唔會認為佢哋有關係。

### 短答題
Q: 點解 one-hot vector 唔適合用嚟衡量詞語之間嘅相似度？
<details>
<summary>答案</summary>
因為任何兩個唔同詞語嘅 one-hot vector 都係正交 (orthogonal) 嘅，佢哋嘅內積 (dot product) 永遠係 0，所以無法表達詞語之間嘅語義相似性。即使 motel 同 hotel 意思好接近，佢哋嘅 one-hot vector 都完全冇重疊。
</details>

### 計算題
Q: 假設詞彙表有 5 個詞：{apple, banana, cat, dog, eat}。寫出 "cat" 同 "dog" 嘅 one-hot vector，並計算佢哋嘅 cosine similarity。
<details>
<summary>答案</summary>

- cat = [0, 0, 1, 0, 0]
- dog = [0, 0, 0, 1, 0]

Cosine similarity 公式：

$$
\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{|\mathbf{a}||\mathbf{b}|}
$$

分子（dot product）：$0 \times 0 + 0 \times 0 + 1 \times 0 + 0 \times 1 + 0 \times 0 = 0$

所以 cosine similarity = $\frac{0}{1 \times 1} = 0$

即使 cat 同 dog 都係動物，one-hot 表示下佢哋嘅 cosine similarity 係 **0**。
</details>

---

## 概念：分佈語義假設 (Distributional Hypothesis)

### 解釋
分佈語義假設 (Distributional Hypothesis) 嘅核心思想係：**一個詞語嘅意思可以由佢周圍經常出現嘅詞語嚟定義**。即係話，如果兩個詞語經常出現喺相似嘅語境 (context) 入面，佢哋嘅意思好大機會都係相似嘅。呢個概念源自 J.R. Firth 嘅名言："You shall know a word by the company it keeps."

基於呢個假設，我哋可以用一個固定大細嘅 window 去收集每個詞語周圍嘅 context words，然後用呢啲 context words 嚟建立詞語嘅向量表示 (vector representation)，呢啲向量就叫做 **embeddings**。

### 例子
考慮 "banking" 呢個詞喺唔同句子入面出現：
- "…government debt problems turning into **banking** crises as happened in 2006…"
- "…saying that Europe needs unified **banking** regulation to replace the hodgepodge…"
- "…India has just given its **banking** system a shot in the arm…"

周圍嘅詞語（如 crises, regulation, system, debt）都同金融相關，呢啲 context words 就構成咗 "banking" 嘅語義表示。

### 短答題
Q: 分佈語義假設 (Distributional Hypothesis) 點樣幫我哋判斷兩個詞語係同義詞 (synonym)？
<details>
<summary>答案</summary>
根據分佈語義假設，同義詞（例如 oculist 同 eye-doctor）傾向出現喺相似嘅語境入面（例如都出現喺 eye、examined 等詞語附近）。所以如果兩個詞語嘅 context word 分佈好相似，我哋就可以推斷佢哋嘅意思好接近。
</details>

### 計算題
Q: 假設用 window size = 1（左右各 1 個詞），喺以下句子中統計 "the" 同 "a" 嘅 context word 分佈：
- "the cat sat on the mat"

分別列出 "the" 同 "a" 嘅 context words（含重複），並指出佢哋有幾多個共同嘅 context word。
<details>
<summary>答案</summary>

"the" 出現兩次：
1. **the** cat → 右邊 context: {cat}
2. on **the** mat → 左邊 context: {on}，右邊 context: {mat}

所以 "the" 嘅 context words = {cat, on, mat}

句子入面冇 "a" 出現，所以呢條句子唔夠用嚟做完整比較。呢個例子說明咗：要用分佈語義，我哋需要**大量語料 (corpus)** 先可以準確估計詞語嘅分佈。
</details>

---

## 概念：共現矩陣 (Co-occurrence Matrix)

### 解釋
共現矩陣係分佈語義嘅具體實現方法。主要有兩種：

1. **詞語-文檔矩陣 (Term-Document Matrix)**：行代表詞語，列代表文檔，每個格仔記錄某個詞語喺某篇文檔出現咗幾多次。維度係 $|V| \times D$（V 係詞彙表大細，D 係文檔數目）。

2. **詞語-詞語矩陣 (Term-Term Matrix / Word-Word Matrix)**：行同列都代表詞語，每個格仔記錄兩個詞語喺某個 context window 內共同出現嘅次數。維度係 $|V| \times |V|$。

相似嘅詞語會有相似嘅向量，因為佢哋傾向喺相似嘅文檔或者語境入面出現。

### 例子
用 Shakespeare 嘅四部劇作嚟建一個 term-document matrix：

|         | As You Like It | Twelfth Night | Julius Caesar | Henry V |
|---------|---------------|---------------|---------------|---------|
| battle  | 1             | 0             | 7             | 13      |
| good    | 114           | 80            | 62            | 89      |
| fool    | 36            | 58            | 1             | 4       |
| wit     | 20            | 15            | 2             | 3       |

可以睇到 "fool" 同 "wit" 主要出現喺喜劇（As You Like It, Twelfth Night），而 "battle" 主要出現喺歷史劇（Julius Caesar, Henry V），反映咗唔同詞語嘅語義分佈。

### 短答題
Q: 詞語-文檔矩陣 (Term-Document Matrix) 同詞語-詞語矩陣 (Term-Term Matrix) 有咩主要分別？
<details>
<summary>答案</summary>
Term-Document Matrix 嘅列代表文檔，記錄每個詞語喺各文檔嘅出現次數，維度係 |V| × D。Term-Term Matrix 嘅列代表詞語，記錄兩個詞語喺 context window 內共同出現嘅次數，維度係 |V| × |V|。前者反映詞語喺文檔層面嘅分佈，後者反映詞語喺局部語境層面嘅共現關係。
</details>

### 計算題
Q: 以下係一個用 window size = ±4 嘅 word-word co-occurrence matrix（部分）：

|             | computer | data | pinch | result | sugar |
|-------------|----------|------|-------|--------|-------|
| apricot     | 0        | 0    | 1     | 0      | 1     |
| pineapple   | 0        | 0    | 1     | 0      | 1     |
| digital     | 2        | 1    | 0     | 1      | 0     |
| information | 1        | 6    | 0     | 4      | 0     |

計算 "apricot" 同 "pineapple" 嘅 cosine similarity，以及 "apricot" 同 "digital" 嘅 cosine similarity。
<details>
<summary>答案</summary>

apricot 向量 = [0, 0, 1, 0, 1]
pineapple 向量 = [0, 0, 1, 0, 1]
digital 向量 = [2, 1, 0, 1, 0]

**apricot vs pineapple:**

$$
\cos(\theta) = \frac{0 \cdot 0 + 0 \cdot 0 + 1 \cdot 1 + 0 \cdot 0 + 1 \cdot 1}{\sqrt{0+0+1+0+1} \cdot \sqrt{0+0+1+0+1}} = \frac{2}{\sqrt{2} \cdot \sqrt{2}} = \frac{2}{2} = 1.0
$$

**apricot vs digital:**

$$
\cos(\theta) = \frac{0 \cdot 2 + 0 \cdot 1 + 1 \cdot 0 + 0 \cdot 1 + 1 \cdot 0}{\sqrt{2} \cdot \sqrt{4+1+0+1+0}} = \frac{0}{\sqrt{2} \cdot \sqrt{6}} = 0
$$

結果：apricot 同 pineapple 嘅 cosine similarity 係 **1.0**（完全相似），apricot 同 digital 嘅 cosine similarity 係 **0**（完全唔相似），符合我哋嘅直覺。
</details>

---

## 概念：TF-IDF 加權 (TF-IDF Weighting)

### 解釋
單純用詞頻 (raw frequency) 嚟做共現矩陣有個問題：好多常見詞語（如 "the", "good"）出現頻率好高但語義價值唔大。**TF-IDF** 就係用嚟解決呢個問題嘅加權方法。

TF-IDF 嘅公式係：

$$
w_{t,d} = (1 + \log(tf_{t,d})) \times \log\left(\frac{N}{df_t}\right)
$$

其中：
- $tf_{t,d}$ = 詞語 $t$ 喺文檔 $d$ 入面出現嘅次數 (Term Frequency)
- $N$ = 總文檔數
- $df_t$ = 包含詞語 $t$ 嘅文檔數 (Document Frequency)

TF-IDF 嘅值會隨住詞語喺文檔入面嘅出現次數增加而增加，同時隨住詞語喺成個語料庫嘅**罕見度**增加而增加。

### 例子
假設你有一個包含 1000 篇新聞嘅語料庫。「的」呢個字幾乎喺每篇都出現（df = 990），而「量子計算」只喺 5 篇出現（df = 5）。

如果某篇文檔入面「量子計算」出現咗 3 次：
- TF 部分 = $1 + \log(3) \approx 1 + 1.10 = 2.10$
- IDF 部分 = $\log(1000/5) = \log(200) \approx 2.30$
- TF-IDF = $2.10 \times 2.30 \approx 4.83$

而「的」出現咗 50 次：
- TF 部分 = $1 + \log(50) \approx 1 + 3.91 = 4.91$
- IDF 部分 = $\log(1000/990) \approx \log(1.01) \approx 0.004$
- TF-IDF = $4.91 \times 0.004 \approx 0.022$

「量子計算」嘅 TF-IDF 遠高過「的」，因為佢更具信息量。

### 短答題
Q: 點解 TF-IDF 可以有效減低常見詞語（如 "good", "the"）嘅重要性？
<details>
<summary>答案</summary>
因為常見詞語嘅 document frequency (df) 好高，佢哋出現喺大部分文檔入面。IDF 部分 $\log(N / df_t)$ 會因為 $df_t$ 接近 $N$ 而趨近 0。所以即使呢啲詞語嘅 term frequency 好高，最終嘅 TF-IDF 值都會好細，從而降低佢哋嘅權重。
</details>

### 計算題
Q: 假設有 10,000 篇文檔嘅語料庫。詞語 "embedding" 出現喺 50 篇文檔中。喺某篇文檔 $d$ 入面，"embedding" 出現咗 8 次。計算 "embedding" 喺文檔 $d$ 嘅 TF-IDF 值。（用自然對數 ln）
<details>
<summary>答案</summary>

$$
w_{t,d} = (1 + \ln(tf_{t,d})) \times \ln\left(\frac{N}{df_t}\right)
$$

$$
= (1 + \ln(8)) \times \ln\left(\frac{10000}{50}\right)
$$

$$
= (1 + 2.079) \times \ln(200)
$$

$$
= 3.079 \times 5.298
$$

$$
\approx 16.31
$$

所以 "embedding" 喺文檔 $d$ 嘅 TF-IDF 值約為 **16.31**。
</details>

---

## 概念：Word2Vec

### 解釋
Word2Vec 係一種用嚟學習**短而密集 (short and dense)** 嘅詞向量嘅方法。相比於 co-occurrence matrix 產生嘅稀疏向量（維度可能去到 50,000+），Word2Vec 產生嘅向量通常只有 50-500 維，而且大部分值都非零。

Word2Vec 嘅核心思想係**自監督學習 (self-supervision)**：唔需要人手標註資料，直接用跑緊嘅文本 (running text) 做訓練數據。佢訓練一個二元分類器 (binary classifier) 去預測：「詞語 w 係咪大機會出現喺 target word 附近？」我哋唔係真正關心呢個預測任務本身，而係攞學到嘅 classifier weights 作為 word embeddings。

Dense vectors 比 sparse vectors 好嘅原因：
1. 做 ML feature 時只需學少量 weights
2. 參數少啲，泛化能力更好，減少 overfitting
3. 更好咁捕捉同義詞關係（sparse vector 入面 "car" 同 "automobile" 係獨立維度）

### 例子
想像你喺讀一本食譜書，經常見到 "apricot jam", "apricot pie", "apricot sauce"。Word2Vec 會學到 "apricot" 同 jam、pie、sauce 呢啲詞語有好強嘅關聯。同時因為 "peach" 都經常同呢啲詞語一齊出現，所以最終 "apricot" 同 "peach" 嘅向量會好接近。整個過程完全唔需要人手話俾模型知 apricot 同 peach 都係水果。

### 短答題
Q: Word2Vec 入面點解話 self-supervision 唔需要人手標註嘅訓練數據？
<details>
<summary>答案</summary>
因為 Word2Vec 直接用文本本身作為訓練信號。喺語料庫入面真正出現喺 target word 附近嘅詞語自動成為 positive examples（正樣本），而隨機抽取嘅詞語成為 negative examples（負樣本）。呢種方式利用咗文本嘅自然結構，完全唔需要人手去標記任何資料。
</details>

### 計算題
Q: 假設一個 Word2Vec 模型用 200 維嘅 dense vector 嚟表示 50,000 個詞語，而另一個模型用 one-hot encoding 表示同樣嘅詞彙表。比較兩個模型嘅 embedding matrix 各自需要儲存幾多個參數？
<details>
<summary>答案</summary>

**Word2Vec (dense):**
- Embedding matrix 大細 = $50{,}000 \times 200 = 10{,}000{,}000$ 個參數

**One-hot encoding:**
- 每個詞語嘅向量維度 = 50,000
- 總參數 = $50{,}000 \times 50{,}000 = 2{,}500{,}000{,}000$ 個參數

Word2Vec 只需要 **10M** 個參數，而 one-hot 需要 **2.5B** 個參數。Dense representation 只係 one-hot 嘅 **0.4%**，大幅減少儲存同計算成本。
</details>

---

## 概念：Skip-gram 模型 (Skip-gram Model)

### 解釋
Skip-gram 係 Word2Vec 嘅兩種架構之一（另一種係 CBOW）。Skip-gram 嘅做法係：**用一個 target word 去預測佢周圍嘅 context words**。

訓練過程：
1. 設定一個 context window（例如 ±2），將 target word 同 window 入面嘅詞語配對作為 **positive examples**
2. 隨機抽取詞彙表入面嘅其他詞語作為 **negative samples**
3. 用 logistic regression 訓練一個分類器去區分 positive 同 negative examples
4. 學到嘅 weights 就係我哋要嘅 word embeddings

Skip-gram 會學到兩組 embedding matrices：
- **Target embedding matrix W**
- **Context embedding matrix C**

最終通常會將兩個矩陣加埋，用 $W[i] + C[i]$ 嚟表示第 $i$ 個詞語。

### 例子
句子："… lemon, a tablespoon of **apricot** jam, a pinch …"

用 window size = ±2，target word 係 "apricot"：
- Positive pairs: (apricot, tablespoon), (apricot, of), (apricot, jam), (apricot, a)
- Negative pairs（隨機抽取）: (apricot, aardvark), (apricot, elephant), …

模型要學識：(apricot, jam) 嘅概率要高，(apricot, aardvark) 嘅概率要低。

### 短答題
Q: Skip-gram 同 CBOW 嘅主要分別係咩？
<details>
<summary>答案</summary>
Skip-gram 係用一個 target word 去預測周圍嘅 context words，而 CBOW (Continuous Bag of Words) 係用周圍嘅 context words 去預測中間嘅 target word。即係話，Skip-gram 嘅輸入係一個詞語、輸出係多個 context words；CBOW 嘅輸入係多個 context words、輸出係一個 target word。
</details>

### 計算題
Q: 假設用 window size = ±2 嘅 Skip-gram 模型處理以下句子：
"I love deep learning very much"
以 "deep" 作為 target word，列出所有 positive (target, context) pairs。如果整句有 6 個詞語，總共可以產生幾多個 positive pairs（每個詞語做一次 target）？
<details>
<summary>答案</summary>

target = "deep"（index 2，由 0 開始），window = ±2：
- (deep, I)：index 0，距離 2 ✓
- (deep, love)：index 1，距離 1 ✓
- (deep, learning)：index 3，距離 1 ✓
- (deep, very)：index 4，距離 2 ✓

所以 "deep" 產生 **4** 個 positive pairs。

全句每個詞語做 target：
| Target   | Context words                | Pairs |
|----------|------------------------------|-------|
| I        | love, deep                   | 2     |
| love     | I, deep, learning            | 3     |
| deep     | I, love, learning, very      | 4     |
| learning | love, deep, very, much       | 4     |
| very     | deep, learning, much         | 3     |
| much     | learning, very               | 2     |

總 positive pairs = $2 + 3 + 4 + 4 + 3 + 2 = $ **18**
</details>

---

## 概念：詞向量可視化 (Visualizing Embeddings)

### 解釋
Word embeddings 通常有幾十到幾百維，人類冇辦法直接「睇到」。所以我哋需要可視化方法：

1. **Cosine similarity 排序**：最簡單嘅方法，揀一個詞語 $w$，計算詞彙表入面所有其他詞語同 $w$ 嘅 cosine similarity，然後由高到低排列，列出最相似嘅幾個詞語。

2. **Hierarchical clustering**：用聚類算法將語義相似嘅詞語分組，畫成樹狀圖 (dendrogram)，顯示邊啲詞語互相接近。

3. **t-SNE**：一種降維 (dimensionality reduction) 技術，可以將高維向量投射到 2D 平面，同時盡量保持詞語之間嘅相對距離關係。

### 例子
假設你用 Word2Vec 訓練完之後，想知 "king" 同邊啲詞語最相似。你計算所有詞語同 "king" 嘅 cosine similarity，排序後可能得到：queen (0.85), prince (0.78), monarch (0.76), emperor (0.71)… 呢個結果非常直觀，幫你驗證 embedding 有冇學到合理嘅語義關係。

### 短答題
Q: 點解 t-SNE 適合用嚟可視化 word embeddings，而唔係直接用 PCA？
<details>
<summary>答案</summary>
t-SNE 特別擅長保持局部鄰近關係 (local neighborhood structure)，即係原本喺高維空間入面接近嘅點，投射到 2D 後都會保持接近。PCA 雖然可以做降維，但佢係線性方法，主要保持全局方差 (global variance)，對於捕捉高維空間入面嘅非線性結構（例如詞語嘅語義聚類）效果冇 t-SNE 咁好。
</details>

### 計算題
Q: 假設有三個詞語嘅 embedding vectors（簡化為 3 維）：
- king = [1.0, 0.8, 0.2]
- queen = [0.9, 0.9, 0.3]
- car = [0.1, 0.2, 0.9]

計算 king 同 queen 嘅 cosine similarity，以及 king 同 car 嘅 cosine similarity，判斷邊對更相似。
<details>
<summary>答案</summary>

**king vs queen:**

$$
\cos(\theta) = \frac{1.0 \times 0.9 + 0.8 \times 0.9 + 0.2 \times 0.3}{\sqrt{1.0^2 + 0.8^2 + 0.2^2} \times \sqrt{0.9^2 + 0.9^2 + 0.3^2}}
$$

$$
= \frac{0.9 + 0.72 + 0.06}{\sqrt{1 + 0.64 + 0.04} \times \sqrt{0.81 + 0.81 + 0.09}}
$$

$$
= \frac{1.68}{\sqrt{1.68} \times \sqrt{1.71}} = \frac{1.68}{1.296 \times 1.308} = \frac{1.68}{1.695} \approx 0.991
$$

**king vs car:**

$$
\cos(\theta) = \frac{1.0 \times 0.1 + 0.8 \times 0.2 + 0.2 \times 0.9}{\sqrt{1.68} \times \sqrt{0.01 + 0.04 + 0.81}}
$$

$$
= \frac{0.1 + 0.16 + 0.18}{1.296 \times \sqrt{0.86}} = \frac{0.44}{1.296 \times 0.927} = \frac{0.44}{1.202} \approx 0.366
$$

king 同 queen 嘅 cosine similarity (**0.991**) 遠高於 king 同 car (**0.366**)，所以 king 同 queen 更相似。
</details>

---

## 概念：詞向量嘅語義特性 (Semantic Properties of Embeddings)

### 解釋
Word embeddings 可以捕捉到好多有趣嘅語義特性：

1. **一階共現 (First-order co-occurrence)**：兩個詞語經常直接一齊出現，例如 "wrote" 同 "book" 經常相鄰出現。

2. **二階共現 (Second-order co-occurrence)**：兩個詞語有相似嘅鄰居詞語，例如 "wrote" 同 "said" 唔會直接一齊出現，但佢哋嘅 context words 好相似。

3. **類比關係 (Analogy)**：最經典嘅發現係向量偏移 (vector offset) 可以捕捉語義關係。例如：

$$
\vec{king} - \vec{man} + \vec{woman} \approx \vec{queen}
$$

呢個意味住「king 同 man 嘅關係」同「queen 同 woman 嘅關係」喺向量空間入面係平行嘅。

embeddings 仲可以捕捉比較級同最高級嘅形態變化，以及詞語語義隨時間嘅演變。

### 例子
經典嘅 analogy 例子：
- king - man + woman ≈ queen（性別關係）
- Paris - France + Italy ≈ Rome（首都關係）
- bigger - big + small ≈ smaller（比較級關係）

呢啲向量算術 (vector arithmetic) 之所以 work，係因為 embedding space 入面相同類型嘅語義關係會表現為相似嘅方向同距離。

### 短答題
Q: 解釋咩係 first-order co-occurrence 同 second-order co-occurrence，並各舉一個例子。
<details>
<summary>答案</summary>
First-order co-occurrence 係指兩個詞語經常直接喺附近出現，例如 "wrote" 同 "book" 經常相鄰（"wrote a book"）。Second-order co-occurrence 係指兩個詞語有相似嘅鄰居，雖然佢哋未必直接一齊出現，例如 "wrote" 同 "said"——佢哋嘅 context words 都包括人名、引號等，所以被認為語義相似。
</details>

### 計算題
Q: 假設以下係 4 維嘅 word embedding：
- man = [1.0, 0.5, 0.2, 0.8]
- woman = [1.0, 0.5, 0.8, 0.2]
- king = [1.5, 1.0, 0.3, 0.9]

用 analogy 公式 $\vec{king} - \vec{man} + \vec{woman}$ 計算預測嘅 "queen" 向量。
<details>
<summary>答案</summary>

$$
\vec{queen}_{pred} = \vec{king} - \vec{man} + \vec{woman}
$$

逐個維度計算：
- 維度 1: $1.5 - 1.0 + 1.0 = 1.5$
- 維度 2: $1.0 - 0.5 + 0.5 = 1.0$
- 維度 3: $0.3 - 0.2 + 0.8 = 0.9$
- 維度 4: $0.9 - 0.8 + 0.2 = 0.3$

預測嘅 queen 向量 = **[1.5, 1.0, 0.9, 0.3]**

留意維度 3 同 4 反映咗性別差異（man 同 king 嘅維度 3 低、維度 4 高；woman 同預測嘅 queen 嘅維度 3 高、維度 4 低），而維度 1 同 2 保持咗「皇族」嘅語義（數值較高）。
</details>

---

## 概念：GloVe — 全局向量 (GloVe — Global Vectors)

### 解釋
GloVe (Global Vectors for Word Representation) 係 Stanford 喺 2014 年提出嘅 word embedding 方法。佢嘅核心思想係：**共現概率嘅比率 (ratios of co-occurrence probabilities) 可以編碼詞語嘅意思**。

GloVe 首先建立共現矩陣 $X$，然後計算共現概率 $P(j|i) = \frac{X_{ij}}{X_i}$。佢嘅目標函數係：

$$
J = \sum_{i,j=1}^{|V|} f(X_{ij}) \left( \mathbf{w}_i^T \mathbf{w}_j + b_i + b_j - \log X_{ij} \right)^2
$$

其中 $f(x)$ 係一個加權函數，用嚟控制唔同共現頻率嘅權重：
- 好罕見嘅共現（noise）應該有較低權重
- 好頻繁嘅共現（如 "the"）都唔應該主導訓練

GloVe 結合咗 count-based 同 prediction-based 方法嘅優點。

### 例子
假設我哋想了解 "ice" 同 "steam" 嘅關係。計算佢哋同唔同 context word 嘅共現概率比率：

- $P(\text{solid} | \text{ice}) / P(\text{solid} | \text{steam})$ → 好大（ice 同 solid 更相關）
- $P(\text{gas} | \text{ice}) / P(\text{gas} | \text{steam})$ → 好細（steam 同 gas 更相關）
- $P(\text{water} | \text{ice}) / P(\text{water} | \text{steam})$ → 接近 1（兩者都同 water 相關）

GloVe 就係利用呢啲比率嚟學習有意義嘅 word vectors。

### 短答題
Q: GloVe 用咗加權函數 $f(x)$ 有咩作用？如果唔用會有咩問題？
<details>
<summary>答案</summary>
加權函數 $f(x)$ 用嚟調節唔同共現頻率對 loss function 嘅貢獻。如果唔用，所有共現會被平等對待，導致好頻繁嘅共現（如包含 "the" 嘅詞對）會主導訓練過程，而罕見但有意義嘅共現會被忽略。$f(x)$ 確保當 $x$ 超過某個閾值 $x_{max}$ 時，權重唔再增加，同時喺 $x$ 好細時賦予較低權重以減少噪音影響。
</details>

### 計算題
Q: 假設 GloVe 嘅加權函數定義為：

$$
f(x) = \begin{cases} (x / x_{max})^\alpha & \text{if } x < x_{max} \\ 1 & \text{otherwise} \end{cases}
$$

設 $x_{max} = 100$，$\alpha = 0.75$。計算 $f(10)$、$f(100)$ 同 $f(500)$ 嘅值。
<details>
<summary>答案</summary>

**f(10):** $x = 10 < 100$，所以：

$$
f(10) = \left(\frac{10}{100}\right)^{0.75} = (0.1)^{0.75} = e^{0.75 \ln(0.1)} = e^{0.75 \times (-2.303)} = e^{-1.727} \approx 0.178
$$

**f(100):** $x = 100 = x_{max}$，取上限：

$$
f(100) = 1
$$

**f(500):** $x = 500 > 100$，所以：

$$
f(500) = 1
$$

結果：$f(10) \approx 0.178$，$f(100) = 1$，$f(500) = 1$。可以睇到罕見嘅共現（x=10）得到較低嘅權重 (0.178)，而頻繁嘅共現（x≥100）權重封頂喺 1。
</details>

---

## 概念：上下文化詞向量 / ELMo (Contextualized Word Embeddings / ELMo)

### 解釋
Word2Vec 同 GloVe 有一個共同嘅問題：每個詞語只有**一個固定嘅向量**，但好多詞語係**多義詞 (polysemous)**。例如 "bank" 可以係「銀行」或者「河岸」，用一個向量根本表達唔到兩種唔同嘅意思。另外，佢哋都處理唔到訓練時未見過嘅 **unknown words**。

**ELMo (Embeddings from Language Models)** 解決咗呢個問題。佢嘅核心做法係：

1. 訓練一個深層嘅**雙向語言模型 (Bidirectional Language Model)**，包含 forward LM 同 backward LM
2. 用 **LSTM** 嘅各層 hidden states 嚟計算每個 token 嘅向量表示
3. 最終嘅 ELMo representation 係各層嘅**加權線性組合 (task-specific linear combination)**：
   - $\gamma^{task}$ 控制 ELMo 對任務嘅整體有用程度
   - $s^{task}$ 係 softmax-normalized 嘅各層權重

因為 ELMo 考慮咗上下文，同一個詞語喺唔同句子入面會有唔同嘅向量。

### 例子
"bank" 喺唔同句子入面：
- "Open a **bank** account" → ELMo 會根據 "account" 等 context 生成一個偏向「銀行」語義嘅向量
- "On the river **bank**" → ELMo 會根據 "river" 等 context 生成一個偏向「河岸」語義嘅向量

用 t-SNE 可視化後，相同語義嘅 "bank" 用法會聚喺一齊，唔同語義嘅會分開。

### 短答題
Q: ELMo 點解要用 LSTM 嘅**多層** hidden states 而唔係只用最頂層？
<details>
<summary>答案</summary>
因為 LSTM 嘅唔同層捕捉到唔同層次嘅語言信息。較低層傾向捕捉語法 (syntactic) 特徵，較高層傾向捕捉語義 (semantic) 特徵。唔同嘅下游任務 (downstream tasks) 可能需要唔同層次嘅信息，所以 ELMo 用一個 task-specific 嘅 softmax-normalized weight $s^{task}$ 嚟自動學習各層嘅最佳組合權重。
</details>

### 計算題
Q: 假設 ELMo 用一個 2 層 LSTM，某個 token 喺各層嘅 hidden state 分別為：
- Layer 0 (token embedding): $\mathbf{h}_0 = [1.0, 2.0]$
- Layer 1: $\mathbf{h}_1 = [3.0, 1.0]$
- Layer 2: $\mathbf{h}_2 = [2.0, 4.0]$

學到嘅 softmax 權重為 $s_0 = 0.2, s_1 = 0.3, s_2 = 0.5$，整體 scaling factor $\gamma = 2.0$。計算呢個 token 嘅 ELMo representation。
<details>
<summary>答案</summary>

ELMo representation 公式：

$$
\text{ELMo} = \gamma \sum_{j=0}^{L} s_j \mathbf{h}_j
$$

先計加權和：

$$
\sum_{j=0}^{2} s_j \mathbf{h}_j = 0.2 \times [1.0, 2.0] + 0.3 \times [3.0, 1.0] + 0.5 \times [2.0, 4.0]
$$

$$
= [0.2, 0.4] + [0.9, 0.3] + [1.0, 2.0] = [2.1, 2.7]
$$

再乘 $\gamma$：

$$
\text{ELMo} = 2.0 \times [2.1, 2.7] = [4.2, 5.4]
$$

呢個 token 嘅 ELMo representation 係 **[4.2, 5.4]**。
</details>

---

## 概念：Count-based vs Prediction-based Embeddings

### 解釋
Word embedding 嘅方法可以分為兩大類：

**Count-based 方法**（如 TF-IDF, co-occurrence matrix）：
- 訓練速度快
- 有效利用統計數據 (efficient usage of statistics)
- 主要用嚟捕捉詞語相似度 (word similarity)
- 缺點：對高頻共現賦予不成比例嘅重要性 (disproportionate importance to large counts)

**Prediction-based 方法**（如 Word2Vec, GloVe）：
- 可以隨住語料庫規模擴展 (scales with corpus size)
- 統計利用效率較低 (inefficient usage of statistics)
- 喺其他任務上表現更好 (improved performance on other tasks)
- 可以捕捉超越詞語相似度嘅複雜模式 (complex patterns beyond word similarity)

GloVe 嘗試結合兩者嘅優勢。

### 例子
如果你嘅任務係搵出同義詞（如 happy 同 joyful），count-based 方法（統計佢哋嘅共現頻率）已經夠用。但如果你嘅任務係做 sentiment analysis 或者 question answering，prediction-based 方法通常表現更好，因為佢哋學到嘅 representation 包含更豐富嘅語義信息。

### 短答題
Q: 點解 GloVe 被認為係 count-based 同 prediction-based 方法嘅結合？
<details>
<summary>答案</summary>
GloVe 先用 count-based 方法建立全局共現矩陣 (global co-occurrence matrix) 嚟收集統計信息，然後用一個 prediction-based 嘅目標函數（weighted least squares regression）嚟訓練 word vectors，學習重現呢啲共現概率嘅比率。所以佢同時利用咗全局統計信息嘅高效性同預測模型嘅表達能力。
</details>

### 計算題
Q: 假設一個 count-based 嘅 co-occurrence matrix 有詞彙量 $|V| = 10{,}000$，而一個 prediction-based 嘅 Word2Vec 模型用 300 維 embedding。比較兩種方法下每個詞語嘅向量維度同整個 embedding matrix 嘅總參數量。
<details>
<summary>答案</summary>

**Count-based (co-occurrence):**
- 每個詞語嘅向量維度 = $|V| = 10{,}000$
- 總參數量 = $|V| \times |V| = 10{,}000 \times 10{,}000 = 100{,}000{,}000$（1 億）

**Prediction-based (Word2Vec):**
- 每個詞語嘅向量維度 = 300
- 總參數量 = $|V| \times d = 10{,}000 \times 300 = 3{,}000{,}000$（300 萬）

Count-based 方法嘅參數量係 prediction-based 嘅 $\frac{100{,}000{,}000}{3{,}000{,}000} \approx 33.3$ 倍。呢個就係 dense vector 嘅一大優勢——大幅減少存儲需求同計算成本。
</details>

---

## 概念總結表

| # | 概念 | 一句解釋 |
|---|------|----------|
| 1 | 詞語語義 (Word Semantics) | 詞語嘅意思可以用向量表示，one-hot vector 因正交性無法捕捉相似度 |
| 2 | 分佈語義假設 (Distributional Hypothesis) | 詞語嘅意思由佢周圍經常出現嘅詞語決定 |
| 3 | 共現矩陣 (Co-occurrence Matrix) | 用 term-document 或 term-term 矩陣記錄詞語嘅共現統計 |
| 4 | TF-IDF 加權 (TF-IDF Weighting) | 結合詞頻同逆文檔頻率，降低常見詞嘅權重、提升罕見詞嘅權重 |
| 5 | Word2Vec | 用自監督學習訓練短而密集嘅詞向量，唔需要人手標註 |
| 6 | Skip-gram 模型 (Skip-gram Model) | 用 target word 預測 context words，學到 target 同 context 兩組 embedding |
| 7 | 詞向量可視化 (Visualizing Embeddings) | 用 cosine similarity 排序、hierarchical clustering 或 t-SNE 嚟可視化高維詞向量 |
| 8 | 語義特性 (Semantic Properties) | 詞向量可以捕捉類比關係（如 king - man + woman ≈ queen）同語義演變 |
| 9 | GloVe | 利用共現概率比率嚟學習詞向量，結合 count-based 同 prediction-based 嘅優點 |
| 10 | ELMo | 用雙向 LSTM 語言模型生成上下文化嘅詞向量，解決多義詞問題 |
