# ki-index – ein persönlicher, kalibrierter Index für KI-generierte Texte

Das Paket schätzt, wie stark ein Text vom eigenen, belegt menschlichen Schreibprofil in Richtung typischer Sprachmodell-Ausgaben abweicht. Es beantwortet damit nicht die allgemeine Frage, ob ein beliebiger Text maschinell erzeugt wurde. Diese Frage lässt sich nach heutigem Forschungsstand für Einzeltexte nicht zuverlässig beantworten (Sadasivan et al., 2023). Das Paket prüft stattdessen die Autorschaft gegen eine persönliche Bezugsgröße. Es eignet sich zur Selbstprüfung, etwa um zu sehen, wie stark eine KI-gestützte Überarbeitung den eigenen Stil verschoben hat. Als Beweismittel gegenüber Dritten taugt es ausdrücklich nicht. Detektoren dieser Art erzeugen nachweislich systematische Fehlalarme, etwa bei Texten von Nicht-Muttersprachlern (Liang et al., 2023).

## Methodik

Jedes Dokument wird satzweise in Abschnitte von etwa 250 Wörtern zerlegt. Für jeden Abschnitt werden drei Gruppen von Merkmalen berechnet.

Die erste Gruppe sind **stilometrische Oberflächenmerkmale** (`stylometry.py`): lexikalische Diversität nach MTLD (McCarthy & Jarvis, 2010), Mittelwert und Variationskoeffizient der Satzlänge, Wortlänge, Interpunktionsprofile (Komma, Gedankenstrich, Doppelpunkt, Semikolon), Dreierreihungen, Aufzählungs- und Markdown-Anteile, Konnektoren- und Funktionswortdichte, Pronomen der ersten Person sowie die Rate einer heuristischen deutschen Liste typischer LLM-Phrasen.

Die zweite Gruppe sind **Merkmale aus Sprachmodell-Wahrscheinlichkeiten** (`lm_scores.py`, optional über `--lm`). Dazu gehören die mittlere Surprisal (Log-Perplexität) und ihre tokenweise Streuung sowie die Burstiness als Variationskoeffizient der satzweisen mittleren Surprisal. Hinzu kommen die analytische Fast-DetectGPT-Diskrepanz

$$d(x)=\frac{\sum_i \log p(x_i\mid x_{<i})-\sum_i \mu_i}{\sqrt{\sum_i \sigma_i^2}},\quad \mu_i=\mathbb{E}_{\tilde x\sim p(\cdot\mid x_{<i})}\log p(\tilde x\mid x_{<i})$$

nach Bao et al. (2024) und der Binoculars-Score nach Hans et al. (2024). Binoculars ist das Verhältnis aus Log-Perplexität und Kreuz-Perplexität zweier Modelle mit identischem Tokenizer, wobei die Rollenverteilung der Referenzimplementierung folgt. Voreingestellt ist das Paar `Qwen/Qwen2.5-1.5B` (Observer) und `Qwen/Qwen2.5-1.5B-Instruct` (Performer), weil beide Deutsch hinreichend gut modellieren und denselben Tokenizer verwenden.

Die dritte Gruppe sind **referenzbezogene Merkmale** (`reference.py`), die aus dem Trainingskorpus gelernt werden. Burrows’ Delta (Burrows, 2002) misst die mittlere absolute z-Abweichung der relativen Häufigkeiten der 150 häufigsten Wörter Ihres eigenen Korpus vom eigenen Zentroid. Ein General-Impostors-Score (Koppel & Winter, 2014) gibt an, in welchem Anteil zufälliger Merkmalsteilmengen ein Abschnitt einem KI-„Impostor“ ähnlicher ist als jedem eigenen Referenzabschnitt. Zwei Raten des datengetriebenen Exzessvokabulars schließlich beruhen auf n-Grammen, die nach dem log-odds-Verhältnis mit informativem Dirichlet-Prior (Monroe et al., 2008) im KI- bzw. im eigenen Korpus überrepräsentiert sind. Berücksichtigt werden nur n-Gramme, die in mindestens drei Dokumenten der begünstigten Klasse vorkommen. Diese Raten sind das empirische deutschsprachige Gegenstück zur Exzessvokabular-Analyse von Kobak et al. (2025).

Alle Merkmale werden an der Verteilung **Ihrer eigenen Texte** z-standardisiert. Ein Koeffizient der logistischen Regression gibt daher die Änderung des Logits je Standardabweichung Ihrer üblichen Variation an. Der Index lautet

$$\text{KI-Index}(x)=g\Big(\beta_0+\sum_k\beta_k\,\frac{f_k(x)-\mu_k^{\text{eigen}}}{\sigma_k^{\text{eigen}}}\Big),$$

wobei $g$ ein auf Out-of-Fold-Scores gelernter Kalibrator ist (Platt-Skalierung oder isotone Regression).

### Maßnahmen gegen Datenleckage

Abschnitte desselben Dokuments sind stark korreliert. Sie werden deshalb bei jeder Aufteilung gemeinsam gehalten (stratifizierte Gruppen-Kreuzvalidierung). Die gelernten Referenzgrößen (MFW-Liste, Zentroid, Impostor-Menge, Markerlisten) würden für Trainingstexte optimistisch verzerrte Werte liefern, weil jeder Text Teil seiner eigenen Referenz wäre. Sie werden im Training daher per innerem Cross-Fitting berechnet. Kalibrator und Entscheidungsschwelle werden ebenfalls ausschließlich auf Out-of-Fold-Scores gelernt. Die Evaluation ist verschachtelt: In jeder äußeren Falte entsteht ein vollständiges Modell einschließlich Kalibrierung und Schwellenwahl. Die Testsuite prüft dies mit einem Nullkorpus aus zwei identisch verteilten Klassen, auf dem die AUC nahe 0,5 bleiben muss.

## Installation

```bash
cd ki-index
pip install -e .            # Stilometrie, Delta, Impostors, Marker
pip install -e ".[lm]"      # zusätzlich torch + transformers für Fast-DetectGPT / Binoculars
```

## Korpus anlegen

```
korpus/
  human/              # nachweislich eigene Texte, möglichst vor Ende 2022 entstanden
    manuskript/       # optional: Unterordner = Gattung
    gutachten/
    mail/
  ai/                 # KI-Texte zu denselben Themen und in denselben Gattungen
    manuskript/
    gutachten/
    mail/
```

Die Validität des Index hängt vor allem an diesen beiden Korpora. Empfehlenswert sind 30 bis 50 eigene Dokumente je Gattung. Das KI-Korpus sollte mit mehreren aktuellen Modellen erzeugt werden, thematisch zu den eigenen Texten passen und ausdrücklich auch Varianten mit Stilvorgaben („schreibe im Stil von …“) sowie nachträglich paraphrasierte oder von Hand redigierte Ausgaben enthalten. Sonst lernt der Index nur, naive Ausgaben mit Standard-Prompt zu erkennen. Weichen die Themen beider Korpora voneinander ab, misst das Exzessvokabular Thema statt Stil. Das Verzeichnis `korpus/` ist in `.gitignore` ausgeschlossen.

## Verwendung

```bash
# 1. Merkmale extrahieren (LM-Merkmale werden gecacht)
python -m ki_index extract --corpus korpus --out features.pkl --lm

# 2. Exzessvokabular inspizieren (Plausibilitätsprüfung: Stil oder Thema?)
python -m ki_index markers --features features.pkl --top 30

# 3. Verschachtelte Validierung mit Bericht (bericht/bericht.md, ROC, Reliability-Diagramm)
python -m ki_index evaluate --features features.pkl --out-dir bericht --genre manuskript

# 4. Endgültiges Modell trainieren
python -m ki_index train --features features.pkl --out manuskript.joblib --genre manuskript

# 5. Neue Texte bewerten (gleiche Extraktionskonfiguration wird automatisch übernommen)
python -m ki_index score --model manuskript.joblib neuer_text.txt
```

Die Bewertung gibt für jedes Dokument den mittleren und maximalen Index, den Verlauf über die Abschnitte, die Delta-Entfernung vom eigenen Profil in Standardabweichungen und die fünf größten Beiträge zum Logit aus ($\beta_k z_k$). Erst diese Aufschlüsselung macht ein Ergebnis interpretierbar: Ein hoher Index, der allein auf Gedankenstriche zurückgeht, ist anders zu bewerten als einer, der von Binoculars, Delta und Exzessvokabular gemeinsam getragen wird.

Für jede Gattung sollte ein eigenes Modell trainiert werden (`--genre`), da sich etwa Mails und Manuskripte stilistisch stärker voneinander unterscheiden als menschliche von maschinellen Texten derselben Gattung.

## Interpretation und Grenzen

Die Entscheidungsschwelle wird so gewählt, dass auf den eigenen Out-of-Fold-Dokumenten höchstens der Anteil `--target-fpr` (Standard 1 %) oberhalb liegt. Bei $n$ eigenen Dokumenten beträgt die empirische Auflösung der Falsch-positiv-Rate jedoch nur $1/n$. Ohne beobachteten Fehlalarm liegt die obere 95-%-Grenze nach der „Rule of three“ bei etwa $3/n$. Der Bericht weist deshalb den positiven prädiktiven Wert für verschiedene Prävalenzen sowohl mit der beobachteten als auch mit dieser konservativen Falsch-positiv-Rate aus. Ist KI-Nutzung im Anwendungskontext selten, kann selbst ein trennscharfer Index überwiegend Fehlalarme produzieren.

Unter etwa 150 Wörtern sind alle Merkmale stark verrauscht. Gezielte Paraphrase, menschliches Nachredigieren und Stil-Prompting senken die Erkennungsleistung. Der Index misst diesen Effekt nur, wenn entsprechende Texte im KI-Korpus enthalten sind. Die heuristische Phrasenliste in `lexicon.py` ist nicht validiert und lässt sich über `--marker-file` ersetzen. Wenn ein Modellanbieter bei der Generierung mitwirkt, ist ein Wasserzeichen das einzige Verfahren mit statistisch belastbarer Nachweisgarantie (Kirchenbauer et al., 2023).

## Tests

```bash
python -m pytest -q
```

Die Tests verwenden synthetische Korpora sowie winzige, zufällig initialisierte GPT-2-Modelle. Dadurch ist kein Modell-Download nötig. Geprüft werden unter anderem die analytische Fast-DetectGPT-Formel gegen eine Monte-Carlo-Schätzung, die Abwesenheit von Leckage auf einem Nullkorpus und die exakte Zerlegung des Logits in Merkmalsbeiträge.

## Literatur

Bao, G., Zhao, Y., Teng, Z., Yang, L., & Zhang, Y. (2024). Fast-DetectGPT: Efficient zero-shot detection of machine-generated text via conditional probability curvature. In *Proceedings of the Twelfth International Conference on Learning Representations (ICLR)*.

Burrows, J. (2002). ‘Delta’: A measure of stylistic difference and a guide to likely authorship. *Literary and Linguistic Computing, 17*(3), 267–287. https://doi.org/10.1093/llc/17.3.267

Hans, A., Schwarzschild, A., Cherepanova, V., Kazemi, H., Saha, A., Goldblum, M., Geiping, J., & Goldstein, T. (2024). Spotting LLMs with Binoculars: Zero-shot detection of machine-generated text. In *Proceedings of the 41st International Conference on Machine Learning* (PMLR 235).

Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., & Goldstein, T. (2023). A watermark for large language models. In *Proceedings of the 40th International Conference on Machine Learning* (PMLR 202, pp. 17061–17084).

Kobak, D., González-Márquez, R., Horvát, E.-Á., & Lause, J. (2025). Delving into LLM-assisted writing in biomedical publications through excess vocabulary. *Science Advances, 11*(27), eadt3813. https://doi.org/10.1126/sciadv.adt3813

Koppel, M., & Winter, Y. (2014). Determining if two documents are written by the same author. *Journal of the Association for Information Science and Technology, 65*(1), 178–187. https://doi.org/10.1002/asi.22954

Liang, W., Yuksekgonul, M., Mao, Y., Wu, E., & Zou, J. (2023). GPT detectors are biased against non-native English writers. *Patterns, 4*(7), 100779. https://doi.org/10.1016/j.patter.2023.100779

McCarthy, P. M., & Jarvis, S. (2010). MTLD, vocd-D, and HD-D: A validation study of sophisticated approaches to lexical diversity assessment. *Behavior Research Methods, 42*(2), 381–392. https://doi.org/10.3758/BRM.42.2.381

Monroe, B. L., Colaresi, M. P., & Quinn, K. M. (2008). Fightin’ words: Lexical feature selection and evaluation for identifying the content of political conflict. *Political Analysis, 16*(4), 372–403. https://doi.org/10.1093/pan/mpn018

Sadasivan, V. S., Kumar, A., Balasubramanian, S., Wang, W., & Feizi, S. (2023). *Can AI-generated text be reliably detected?* arXiv. https://doi.org/10.48550/arXiv.2303.11156
