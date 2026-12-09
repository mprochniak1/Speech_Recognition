# Sprawozdanie - Laboratorium 7

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy

**Zajęcia nr / temat:** 7 - Budowa i uczenie Char-RNN (projekt generacyjny, część 2)

**Autor / grupa:** Maciej Próchniak / Gr. 3

**Data:** 10.12.2026

## 1. Cel ćwiczenia

Wytrenowanie modelu Char-RNN przewidującego następny znak w korpusie z laboratorium 6, porównanie dwóch wariantów modelu i zapisanie najlepszego checkpointu wybranego wariantu do generowania tekstu.

## 2. Metoda i implementacja

Użyto PyTorcha 2.14.1 na GPU Tesla T4 w Colabie, NumPy i matplotlib.

Korpus, podział i słownik są takie same jak na laboratorium 6 (I tom „Lalki”, 772483 znaki, trening z rozdziałów I-XVIII, walidacja z XIX, test z XX, V = 101). Plik TXT pobrano z Wolnych Lektur i wgrano do Colaba, bo serwer blokował pobieranie z notatnika.

Wybrano SEKW = 100, bo daje dłuższy kontekst niż 10 i 40, a nie zwiększa czterokrotnie kosztu kroku jak 400. Okna treningowe mają krok 1, a walidacyjne i testowe nie nachodzą na siebie, więc każdy ich znak oceniano raz. Stratę liczono jako średnią entropię krzyżową po wszystkich pozycjach, ważąc batche liczbą celów, a PPL jako exp(średniej straty). Walidację wykonywano w trybie ewaluacji bez liczenia gradientów.

Model składa się z embeddingu (64), jednej warstwy GRU lub LSTM ze stanem ukrytym 256 i warstwy liniowej na 101 znaków. W treningu dostawał prawdziwe znaki z tekstu (teacher forcing), a każde okno zaczynało się od stanu zerowego. Ustawienia to Adam (lr = 0,002), przycinanie gradientu do 5, batch 64 i ziarno 0, dzięki któremu oba warianty dostały te same batche w tej samej kolejności.

Na podstawie czasu 50 aktualizacji (7,7 ms dla GRU i 7,0 ms dla LSTM) limit pilotażu ustalono na 3000 kroków, czyli tyle, ile mieści się w 120 s, ale nie więcej niż 3000. Walidację wykonano po 750, 1500, 2250 i 3000 krokach, a do dalszego treningu wybierano wariant z niższą PPL, przy różnicy poniżej 1% szybszy.

Wybrany wariant uczono od nowa przez 30000 kroków (ok. 2,9 epoki, budżet 600 s z górną granicą 30000) z walidacją co 750 kroków. Checkpoint best zapisywano przy każdej najniższej stracie walidacyjnej razem z konfiguracją, mapowaniami stoi i itos oraz SEKW. Na koniec wczytano go w osobnym procesie Pythona i wygenerowano 300 znaków od „Wokulski ” z temperaturą 0,8.

Kod. Cały kod znajduje się w pliku lab7_Maciej_Próchniak.ipynb w repozytorium:

https://github.com/mprochniak1/Speech_Recognition/tree/main/Lab7

## 3. Wyniki

### Pilotaż

| Wariant | Parametry | PPL po 750 | PPL po 1500 | PPL po 2250 | PPL po 3000 | Czas treningu [s] |
|---|---|---|---|---|---|---|
| GRU, 1 warstwa | 279717 | 4,520 | 4,207 | 4,144 | 4,148 | 20,7 |
| LSTM, 1 warstwa | 362149 | 5,261 | 4,556 | 4,320 | 4,198 | 24,6 |

![Walidacyjna PPL w pilotażu](pilotaz_ppl.png)

Po 3000 krokach GRU ma PPL o 1,22% niższą niż LSTM i trenował się szybciej, więc wybrano je do dłuższego treningu.

### Dłuższy trening GRU

![Strata treningowa i walidacyjna z zaznaczonym checkpointem best](trening_best.png)

| Krok | Strata treningowa | Strata walidacyjna | PPL walidacyjna |
|---|---|---|---|
| 750 | 1,8745 | 1,5085 | 4,520 |
| 2250 (best) | 1,3768 | 1,4217 | 4,144 |
| 7500 | 1,2218 | 1,4531 | 4,276 |
| 15000 | 1,1797 | 1,4887 | 4,431 |
| 30000 | 1,1583 | 1,5166 | 4,557 |

Przed treningiem strata walidacyjna wynosiła 4,6426 (PPL 103,81), czyli była zbliżona do straty rozkładu równomiernego na 101 znaków (4,6151, PPL 101). Trening trwał 220,5 s bez czasu walidacji.

### Test checkpointu best

| Zbiór | Strata | PPL |
|---|---|---|
| walidacja | 1,4217 | 4,144 |
| test | 1,5994 | 4,950 |

### Sprawdzenie checkpointu

Strata walidacyjna policzona od nowa po wczytaniu checkpointu (1,4217) zgadza się z zapisaną podczas treningu. W nowym procesie model odtworzono z zapisanej konfiguracji (GRU, 1 warstwa, embedding 64, stan ukryty 256, V = 101). Poniżej znajduje się kontynuacja wygenerowana od początku „Wokulski ”.

„Wokulski kobiety?…

Wszedł kwesty spiekolami, ale w surduta i siedział o niepodobne do Wokulskiego. Owszemu na parę dyrektoragował mi kapelusz koło darzyka, który krzesło uprzyjami i deszczem ludzie trochę do szmorskie konia i pana Krzeszowskim. Służący pół gabinetu zaszczyte podniósł, ażeby najwyższe jej wi”

## 4. Analiza i interpretacja

W pilotażu GRU prowadziło przy każdym pomiarze, ale różnica malała z 0,741 po 750 krokach do 0,050 po 3000. GRU przestało się poprawiać po 2250 krokach, a PPL LSTM nadal spadała, więc przy dłuższym pilotażu LSTM mogłoby je dogonić. LSTM ma o ok. 29% więcej parametrów i w pilotażu trenował się dłużej (24,6 wobec 20,7 s), chociaż w krótkim pomiarze 50 kroków był szybszy. Porównanie opiera się na jednym ziarnie, więc różnica 1,22% jest niewielka.

Najniższą stratę walidacyjną model osiągnął już po 2250 krokach, czyli po ok. 0,22 epoki. Później strata treningowa spadała z 1,3768 do 1,1583, a walidacyjna rosła do 1,5166, co wskazuje na przeuczenie. Okna treningowe nachodzą na siebie z krokiem 1, więc do kroku 2250 model przetworzył 14,4 mln pozycji, czyli ok. 22 razy więcej niż liczba znaków treningu. Na początku krzywa treningowa leży powyżej walidacyjnej, bo jest średnią z całego odcinka 750 kroków razem z pierwszymi, najgorszymi krokami. Walidację wykonywano co 750 kroków, więc rzeczywiste minimum mogło wypaść między 1500 a 3000 krokiem.

PPL na teście (4,950) jest o ok. 19% wyższa niż na walidacji (4,144). Test to rozdział XX, czyli pamiętnik pisany w pierwszej osobie, a walidacja to narracja rozdziału XIX, poza tym checkpoint wybierano na walidacji. Obie wartości są jednak ponad 20 razy niższe niż przed treningiem. Wygenerowany tekst ma polskie końcówki, interpunkcję i nazwiska z powieści (Wokulskiego, Krzeszowskim), ale zawiera nieistniejące słowa, np. spiekolami czy darzyka, i nie ma sensu.

## 5. Wnioski

Przy tych samych batchach i 3000 aktualizacjach jednowarstwowe GRU osiągnęło nieco niższą walidacyjną PPL niż LSTM (4,148 wobec 4,198) przy o ok. 23% mniejszej liczbie parametrów, więc wybrano je do dłuższego treningu. Najniższą stratę walidacyjną (1,4217, PPL 4,144) model osiągnął już po 2250 krokach, a dalszy trening obniżał tylko stratę treningową, co wskazuje na przeuczenie. Na zbiorze testowym checkpoint best uzyskał stratę 1,5994 i PPL 4,950, a po wczytaniu w nowym procesie generuje tekst przypominający język powieści, choć z wieloma nieistniejącymi słowami. Przeuczenie mógłby ograniczyć dropout, mniejszy model albo częstsza walidacja na początku treningu.
