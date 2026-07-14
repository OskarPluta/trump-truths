# Studium przypadku: analiza wpisów Donalda Trumpa w Truth Social

**Autor:** Oskar Pluta  
**Wersja danych:** Kaggle `epurevsuren/donald-trump-truths-dataset/versions/1`  
**Kod analizy:** [`analysis.ipynb`](analysis.ipynb)

## Streszczenie

Projekt łączy klasyczne modelowanie tematów, embeddingi zdaniowe i eksploracyjne
badanie relacji między treścią wpisów a zachowaniem wybranych funduszy ETF.
Analiza obejmuje 6 903 wpisów z okresu 2024-11-01–2026-05-12.
Po odrzuceniu repostów i bardzo krótkich tekstów do modelowania tematów pozostaje ich
4 777.

## Dane i przygotowanie

Źródłem jest [Donald Trump Truths Dataset](https://www.kaggle.com/datasets/epurevsuren/donald-trump-truths-dataset/versions/1).
Zaangażowanie zdefiniowano jako sumę `favorites + retweets + replies`. Tekst
oczyszczono z adresów URL, prefiksu `RT:`, znaczników `@`/`#`, cyfr i znaków
niealfabetycznych. Daty interpretowano w UTC, a klasę zaangażowania utworzono
przez podział na tercyle.

| Cecha | Wartość |
| --- | --- |
| Liczba rekordów | 6 903 |
| Zakres dat UTC | 2024-11-01 -- 2026-05-12 |
| Liczba atrybutów | 25 |
| Wpisy autorskie | 6 267 |
| Reposty | 636 |
| Dokumenty użyte do modelowania tematów | 4 777 |
| Klasa high w dokumentach modelowania | 45.1% |
| Mediana zaangażowania | 25 064 |
| Średnia zaangażowania | 29 712 |
| Maksimum zaangażowania | 208 402 |
| Klasy popularności | low: 2301 / medium: 2301 / high: 2301 |


## Zaangażowanie i aktywność

![Rozkład zaangażowania](figures/engagement_distribution.png)

Korelacje Spearmana opisują współwystępowanie cech, a nie efekt przyczynowy.

| Atrybut | rho Spearmana z zaangażowaniem |
| --- | --- |
| contains_url | -0.532 |
| is_rt | -0.254 |
| question_count | 0.059 |
| uppercase_ratio | 0.265 |
| text_length | 0.278 |
| word_count | 0.423 |
| exclamation_count | 0.435 |


![Aktywność dzienna](figures/posts_per_day_peaks.png)

Najbardziej aktywne dni trzeba interpretować razem z udziałem repostów i linków:

| date_utc | n | original_posts | reposts | url_share | high_share | mean_engagement |
| --- | --- | --- | --- | --- | --- | --- |
| 2025-03-10 | 131 | 131 | 0 | 0.924 | 0.023 | 11 109.06 |
| 2025-11-03 | 121 | 121 | 0 | 0.017 | 0.025 | 12 938.35 |
| 2025-12-02 | 90 | 16 | 74 | 0.900 | 0.044 | 12 562.73 |
| 2026-01-23 | 85 | 49 | 36 | 0.576 | 0.094 | 13 620.85 |
| 2025-12-25 | 71 | 7 | 64 | 0.958 | 0.056 | 12 697.08 |
| 2026-02-27 | 69 | 65 | 4 | 0.551 | 0.014 | 11 854.80 |
| 2026-02-17 | 50 | 50 | 0 | 0.080 | 0.040 | 13 681.40 |
| 2026-01-05 | 49 | 6 | 43 | 0.898 | 0.163 | 18 906.33 |


## Modele klasyczne: K-means, NMF i LDA

Wspólna reprezentacja TF-IDF ma maksymalnie 5000 cech, progi `min_df=5` i
`max_df=0.85`, unigramy i bigramy. LDA korzysta z analogicznej macierzy zliczeń.
Sylwetkę liczono na deterministycznej próbie maksymalnie 2000 dokumentów.
Stabilność ARI jest średnią ze wszystkich par pięciu uruchomień z ziarnami
40–44. Spójność UMass obliczono dla dziesięciu najważniejszych terminów.

![Dobór K-means](figures/kmeans_silhouette.png)

Najwyższą sylwetkę w zakresie 4–10 uzyskało `k=4` (0.025).
Do porównania metod i interpretacji pozostawiono osiem grup, zgodnie z celem
porównania modeli o tej samej liczbie tematów.

| n_clusters | silhouette_cosine | largest_cluster_share | inertia |
| --- | --- | --- | --- |
| 4 | 0.025 | 0.665 | 4 555.07 |
| 5 | 0.018 | 0.636 | 4 535.84 |
| 6 | 0.019 | 0.527 | 4 524.33 |
| 7 | 0.020 | 0.528 | 4 506.76 |
| 8 | 0.006 | 0.503 | 4 496.21 |
| 9 | 0.023 | 0.443 | 4 483.72 |
| 10 | 0.024 | 0.373 | 4 477.51 |


| method | n_topics | silhouette_mean | silhouette_std | umass_mean | umass_std | largest_cluster_mean | ari_mean | ari_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kmeans | 8 | 0.014 | 0.008 | -1.56 | 0.109 | 0.501 | 0.656 | 0.050 |
| lda | 8 | 0.020 | 0.013 | -1.47 | 0.136 | 0.253 | 0.209 | 0.018 |
| nmf | 8 | 0.024 | 0.005 | -1.51 | 0.041 | 0.296 | 0.766 | 0.198 |


NMF osiągnął średnią stabilność ARI 0.766 i średnią sylwetkę
0.024. Niskie sylwetki oznaczają, że wpisy tworzą
miękkie osie interpretacji, a nie jednoznacznie rozdzielone klasy.

### Tematy K-means

| topic | top_terms |
| --- | --- |
| 0 | make great, make, great, congratulations, welcome, honor thank, republicans, best, great honor, years |
| 1 | indiana, state, state senate, senate, senate district, state senator, hoosier values, protect hoosier, hoosier, values |
| 2 | news, fake, fake news, new york, york, new, york times, times, media, cnn |
| 3 | white, white house, congratulations, house, pleased, announce, serve, pleased announce, united, united states |
| 4 | democrats, great, country, republicans, big, republican, vote, left, biden, make |
| 5 | secure, second amendment, siege second, amendment, siege, congressional district, second, congressional, total endorsement, endorsement |
| 6 | united, united states, states, thank, matter, thank attention, attention, attention matter, countries, tariffs |
| 7 | great, djt, thank, just, iran, time, people, country, world, going |


### Tematy NMF

| Temat | Interpretacja | Najważniejsze terminy |
| --- | --- | --- |
| 0 | Poparcia, energia i 2A | secure, congressional district, congressional, second amendment, siege second, amendment, siege, second, energy, total endorsement |
| 1 | Konflikt partyjny | country, democrats, just, people, biden, left, radical, going, radical left, like |
| 2 | Mobilizacja i pochwały | make great, make, great, congratulations, honor, great djt, great honor, vote, republicans, deal |
| 3 | Nominacje i sądy | united, states, united states, congratulations, court, announce, pleased, serve, pleased announce, judge |
| 4 | Geopolityka i komunikaty | thank, matter, thank attention, attention, attention matter, iran, deal, china, matter djt, united |
| 5 | Biały Dom i wydarzenia | white, white house, house, beautiful, honor, ballroom, great honor, great, today, big |
| 6 | Media i amplifikacja | djt, news, new, fake, fake news, york, new york, york times, times, great |
| 7 | Poparcia stanowe i Indiana | state, indiana, senate, senator, state senate, state senator, senate district, republican, rino, values |


| Temat | Interpretacja | n | udział | średnie_zaangażowanie | mediana_zaangażowania | klasa_high | średnia_waga |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Poparcia, energia i 2A | 458 | 0.096 | 16 111.58 | 14 340.00 | 0.046 | 0.125 |
| 1 | Konflikt partyjny | 1383 | 0.290 | 37 903.63 | 33 988.00 | 0.546 | 0.037 |
| 2 | Mobilizacja i pochwały | 285 | 0.060 | 40 788.76 | 36 420.00 | 0.600 | 0.095 |
| 3 | Nominacje i sądy | 744 | 0.156 | 35 718.54 | 29 368.50 | 0.425 | 0.079 |
| 4 | Geopolityka i komunikaty | 617 | 0.129 | 42 485.18 | 37 898.00 | 0.618 | 0.073 |
| 5 | Biały Dom i wydarzenia | 297 | 0.062 | 32 147.20 | 27 444.00 | 0.377 | 0.093 |
| 6 | Media i amplifikacja | 681 | 0.143 | 35 035.11 | 31 713.00 | 0.482 | 0.070 |
| 7 | Poparcia stanowe i Indiana | 312 | 0.065 | 25 550.94 | 23 178.00 | 0.228 | 0.086 |


![Zaangażowanie w tematach NMF](figures/nmf_topic_engagement.png)

![Klasy zaangażowania w tematach NMF](figures/nmf_engagement_heatmap.png)

### Tematy LDA

| topic | top_terms |
| --- | --- |
| 0 | great, make, thank, big, make great, administration, beautiful, border, work, law |
| 1 | state, indiana, country, states, democrats, senate, republicans, men, women, rino |
| 2 | congratulations, states, united, great, united states, white, white house, house, pleased, announce |
| 3 | news, fake, new, great, new york, york, fake news, times, just, people |
| 4 | state, complete total, endorsement, total, complete, total endorsement, let, district, promote, election |
| 5 | country, people, democrats, great, biden, left, just, time, like, radical |
| 6 | secure, energy, border, military, congressman, congressional, second, congressional district, second amendment, siege |
| 7 | united, states, united states, thank, iran, great, matter, attention, thank attention, attention matter |


## BERTopic i embeddingi

Porównano bazowy `all-MiniLM-L6-v2`, bazowy `BAAI/bge-small-en` oraz wariant
BGE z mniejszym sąsiedztwem UMAP i mniejszym minimalnym klastrem HDBSCAN.
Wszystkie warianty używają tego samego podzbioru dokumentów co modele klasyczne.

![Porównanie BERTopic](figures/bertopic_comparison.png)

| variant | n_topics | outlier_rate | largest_topic_share | silhouette_cosine | davies_bouldin | calinski_harabasz |
| --- | --- | --- | --- | --- | --- | --- |
| MiniLM baseline | 9 | 0.183 | 0.154 | 0.068 | 3.93 | 81.98 |
| BGE-small baseline | 4 | 0.095 | 0.434 | 0.020 | 4.32 | 135.87 |
| BGE-small tuned | 18 | 0.256 | 0.119 | 0.072 | 3.70 | 51.13 |


Najwyższą sylwetkę uzyskał wariant **BGE-small tuned**
(0.072), tworząc 18
tematów i oznaczając 25.6% dokumentów jako outliery.

Największe tematy finalnego wariantu BGE:

| topic | n | top_words |
| --- | --- | --- |
| 0 | 569 | secure, endorsement, total endorsement, complete total endorsement, complete total, complete, energy, second amendment |
| 1 | 433 | biden, country, democrats, illegal, criminals, radical, left, people |
| 2 | 333 | congratulations, pleased, announce, serve, pleased announce, law, united, united states |
| 3 | 327 | iran, israel, donald, united, president, trump, donald trump, united states |
| 4 | 315 | tariffs, united, states, united states, china, trade, countries, tariff |
| 5 | 300 | great, djt, thank, president, honor, america, live, president djt |
| 6 | 211 | great, governor, state, republican, massie, kentucky, people, ed |
| 7 | 186 | fake, news, fake news, ratings, kamala, abc, trump, just |
| 8 | 133 | republicans, democrats, filibuster, save, save america, america act, save america act, terminate |
| 9 | 111 | ukraine, russia, war, president, putin, peace, russia ukraine, zelenskyy |
| 10 | 111 | big beautiful, beautiful, big, tax, great, republicans, cuts, house |
| 11 | 107 | foxnews, fox, tonight, interviewed, great, levin, mark levin, djt |


## Rzadkie motywy i etykiety semantyczne

Słowniki zdarzeń uzupełniają modele nienadzorowane o motywy zbyt rzadkie, aby
tworzyły osobny temat.

| Słownik | n | udział | top miesiąc | top dzień | śr. zaang. | klasa high |
| --- | --- | --- | --- | --- | --- | --- |
| Imigracja i granica | 956 | 0.138 | 2025-11 | 2025-11-03 | 27 589.46 | 0.291 |
| Wojny i geopolityka | 880 | 0.127 | 2026-04 | 2025-11-03 | 38 262.73 | 0.517 |
| Giełda, taryfy i handel | 571 | 0.083 | 2025-04 | 2025-03-10 | 37 845.87 | 0.545 |
| Epstein/lista klientów | 67 | 0.010 | 2025-07 | 2025-07-18 | 46 397.19 | 0.627 |
| Wenezuela/Maduro | 55 | 0.008 | 2026-01 | 2026-01-09 | 45 680.25 | 0.691 |


| theme | date_utc | n | mean_engagement | high_share |
| --- | --- | --- | --- | --- |
| Imigracja i granica | 2025-11-03 | 106 | 11 315.46 | 0.009 |
| Wojny i geopolityka | 2025-11-03 | 22 | 12 648.95 | 0.045 |
| Giełda, taryfy i handel | 2025-03-10 | 14 | 11 436.07 | 0.00 |
| Epstein/lista klientów | 2025-07-18 | 4 | 55 529.50 | 1.00 |
| Wenezuela/Maduro | 2026-01-09 | 4 | 38 528.75 | 0.500 |


![Oś czasu słowników](figures/theme_timeline.png)

Etykiety zdarzeń i sentymentu są wybierane na podstawie podobieństwa embeddingów
do jawnych opisów klas. Nie są ręcznie zweryfikowanymi etykietami prawdy.

| label_family | label | n | mean_score |
| --- | --- | --- | --- |
| event | attack | 264 | 0.804 |
| event | geopolitical_risk | 1351 | 0.823 |
| event | investment_jobs | 117 | 0.821 |
| event | legal_regulatory | 243 | 0.811 |
| event | neutral_announcement | 480 | 0.811 |
| event | policy_support | 1966 | 0.822 |
| event | policy_threat | 254 | 0.840 |
| event | praise | 102 | 0.804 |
| sentiment | mixed | 9 | 0.783 |
| sentiment | negative | 1743 | 0.801 |
| sentiment | neutral | 353 | 0.801 |
| sentiment | positive | 2672 | 0.810 |


Przykłady wykorzystane do kontroli interpretacji pochodzą bezpośrednio z wpisów:

- [rynek, taryfy i stopy procentowe](https://truthsocial.com/@realDonaldTrump/114829408208555940),
- [Wenezuela i Nicolás Maduro](https://truthsocial.com/@realDonaldTrump/115830428767897167),
- [Pam Bondi i Jeffrey Epstein](https://truthsocial.com/@realDonaldTrump/116058518017586892).

## Eksploracyjne mapowanie tematów na ETF-y

Opis każdego tematu porównano semantycznie z opisami piętnastu ETF-ów. Temat
uznano za rynkowy tylko wtedy, gdy najlepsze podobieństwo rynkowe przewyższało
wynik klasy `not_market_related` o co najmniej 0.02. Wynik jest heurystyką
podobieństwa tekstowego, a nie stwierdzeniem ekspozycji ekonomicznej.

| cluster | n_posts | top_words | kind | market_score | etf | etf_score |
| --- | --- | --- | --- | --- | --- | --- |
| 12 | 82 | late, rates, powell, fed, inflation, jerome, late powell, rate | macro_economic | 0.862 | GLD | 0.842 |
| 3 | 327 | iran, israel, donald, united, president, trump, donald trump, united states | geopolitical_risk | 0.841 | ITA | 0.820 |
| 9 | 111 | ukraine, russia, war, president, putin, peace, russia ukraine, zelenskyy | geopolitical_risk | 0.836 | FXI | 0.783 |
| 10 | 111 | big beautiful, beautiful, big, tax, great, republicans, cuts, house | macro_economic | 0.833 | FXI | 0.809 |
| 4 | 315 | tariffs, united, states, united states, china, trade, countries, tariff | macro_economic | 0.820 | FXI | 0.811 |
| 17 | 60 | trump, epa, president trump, zeldin, lee zeldin, lee, president, coal | commodity_related | 0.818 | FXI | 0.810 |


## Badanie zdarzeń

Dla wpisów przypisanych do tematu mapowanego na `GLD` obliczono średnią
stopę anormalną względem SPY w oknie ±5 sesji. Wielokrotne wpisy z tego samego
dnia, tematu i ETF-u tworzą jedno zdarzenie. Pierwszą ceną wejścia jest sesja
po dacie publikacji, więc przyszłe ceny nie trafiają do cech.

![Badanie zdarzeń](figures/market_event_study.png)

Końcowa skumulowana średnia stopa anormalna w pokazanym oknie wyniosła
0.50%. Próbka obejmuje 655 zagregowanych obserwacji użytych
w dalszym eksperymencie predykcyjnym.

## Eksperyment predykcyjny

Etykieta `long` oznacza przyszłą pięciosesyjną stopę anormalną powyżej 2%.
Podział jest chronologiczny: kodery kategorii i skalowanie liczb są dopasowane
wyłącznie do części treningowej. Cechy obejmują embedding tekstu oraz informacje
dostępne w chwili publikacji; przyszłe stopy zwrotu służą wyłącznie jako etykieta.

| model | train_events | test_events | cutoff_date | accuracy | balanced_accuracy | precision_long | recall_long | f1_long | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 528 | 127 | 2026-02-06 | 0.906 | 0.500 | 0.00 | 0.00 | 0.00 | 0.500 |
| logreg | 528 | 127 | 2026-02-06 | 0.669 | 0.593 | 0.143 | 0.500 | 0.222 | 0.654 |
| hgb | 528 | 127 | 2026-02-06 | 0.898 | 0.496 | 0.00 | 0.00 | 0.00 | 0.467 |


| hgb_pred | events | mean_abnormal_return | median_abnormal_return |
| --- | --- | --- | --- |
| long | 1 | -0.012 | -0.012 |
| no_long | 126 | -0.014 | -0.013 |


![Prawdopodobieństwo modelu i przyszły zwrot](figures/market_prediction_scores.png)

Model musi być porównywany z naiwną bazą. Nawet wynik lepszy od bazy na tym
pojedynczym podziale nie stanowi walidacji strategii inwestycyjnej.

## Ograniczenia

1. Niskie sylwetki pokazują słabe geometryczne rozdzielenie tematów.
2. Nazwy tematów i słowniki są interpretacjami autora.
3. BERTopic ma outliery, a wyniki UMAP/HDBSCAN zależą od parametrów.
4. Modelowanie tematów wykorzystuje cały korpus, więc część finansowa ma charakter
   transdukcyjny, choć nie używa przyszłych zwrotów jako cech.
5. Mapowanie ETF jest semantyczne i nie mierzy faktycznej ekspozycji spółek.
6. Zdarzenia polityczne nakładają się w czasie, a kontrola SPY nie usuwa wszystkich
   wspólnych czynników rynkowych.
7. Jeden chronologiczny podział i mała liczba zdarzeń nie wystarczają do oceny
   stabilności modelu inwestycyjnego.

## Wnioski

Klasyczne modele dają stabilne, szerokie osie tematyczne, podczas gdy BERTopic
wydziela mniejsze rdzenie semantyczne kosztem większej liczby outlierów. Słowniki
pomagają śledzić rzadkie epizody. Część rynkowa pokazuje techniczny sposób budowy
hipotez z treści wpisów, lecz jej wyniki pozostają eksploracyjne i wymagają
niezależnej walidacji przed jakimkolwiek zastosowaniem praktycznym.
