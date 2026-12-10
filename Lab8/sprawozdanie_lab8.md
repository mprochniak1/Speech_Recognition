# Sprawozdanie - Laboratorium 8

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy

**Zajęcia nr / temat:** 8 - Generowanie i ocena tekstu (projekt generacyjny, część 3)

**Autor / grupa:** Maciej Próchniak / Gr. 3

**Data:** 10.12.2026

## 1. Cel ćwiczenia

Sprawdzenie, jak długość tekstu startowego, temperatura oraz filtry top-k i top-p wpływają na kontynuacje generowane przez Char-RNN z laboratorium 7, oraz porównanie jego próbek z próbkami polskiego modelu językowego papuGaPT2.

## 2. Metoda i implementacja

Użyto PyTorcha 2.14.1 i biblioteki transformers w Colabie. Wszystkie obliczenia wykonano na CPU, żeby te same ziarna dawały powtarzalne próbki.

Wczytano checkpoint char_rnn_best.pt z laboratorium 7 (krok 2250, strata walidacyjna 1,4217). Plik otwarto przez torch.load, z zapisanej konfiguracji odtworzono model (GRU, 1 warstwa, embedding 64, stan ukryty 256, V = 101, 279717 parametrów), wczytano wagi przez load_state_dict i przełączono model w tryb ewaluacji. Znaki kodowano i dekodowano zapisanymi mapowaniami stoi i itos. Z checkpointu i sprawozdania z laboratorium 7 wynika SEKW = 100. Do oceny pisowni użyto zbioru treningowego „Lalki” przygotowanego tak samo jak na laboratorium 6 (657253 znaki, 20255 różnych słów), a jego słownik znaków zgadza się z zapisanym w checkpoincie.

| Tekst startowy | Długość | Treść |
|---|---|---|
| krótki, zgodny z korpusem | 30 znaków | „Pan Ignacy wszedł do sklepu i ” |
| krótki, inny temat | 29 znaków | „Kierowca włączył nawigację i ” |
| długi, zgodny z korpusem | 100 znaków | „Był mroźny wieczór. Na Krakowskim Przedmieściu zapalano już latarnie. Pan Ignacy wszedł do sklepu i ” |

Długi początek powstał przez dopisanie wcześniejszego kontekstu przed krótkim początkiem zgodnym z korpusem, więc oba kończą się tym samym fragmentem. Wszystkie znaki trzech początków występują w słowniku, a model dostawał cały tekst startowy. Dla każdego początku wygenerowano 150 nowych znaków metodą greedy (raz) oraz próbkowaniem przy T = 0,3, 0,8, 1,0, 1,5 i 2,0 bez filtra, przy T = 1,0 z top-k = 5 i przy T = 1,0 z top-p = 0,9. Każdą próbę z losowaniem powtórzono dla ziaren 0, 1 i 2, co razem z greedy dało 66 próbek zapisanych w notatniku. Dla każdej próbki policzono odsetek słów występujących w zbiorze treningowym (bez ostatniego, uciętego słowa) oraz długość najdłuższego fragmentu, który pojawia się w kontynuacji co najmniej dwa razy.

Do porównania użyto modelu flax-community/papuGaPT2 z obu krótkimi początkami, T = 1,0, top-p = 0,9 i top_k = 0 (bez filtra top-k), tymi samymi ziarnami i limitem 80 nowych tokenów. Porównywano pierwsze 150 znaków kontynuacji z próbkami Char-RNN przy tych samych ustawieniach i ziarnach. Początki podano papuGaPT2 bez końcowej spacji, bo jego tokenizer dołącza spację do następnego tokenu.

Kod. Cały kod znajduje się w pliku lab8_Maciej_Próchniak.ipynb w repozytorium:

https://github.com/mprochniak1/Speech_Recognition/tree/main/Lab8

## 3. Wyniki

### Wpływ ustawień dekodowania

| Ustawienie | Słowa z treningu, krótki z korpusu [%] | Inny temat [%] | Długi z korpusu [%] | Najdłuższe powtórzenie, krótki z korpusu | Inny temat | Długi z korpusu |
|---|---|---|---|---|---|---|
| greedy | 100,0 | 100,0 | 100,0 | 114,0 | 82,0 | 114,0 |
| T = 0,3 | 97,4 | 94,8 | 94,2 | 10,7 | 15,0 | 10,3 |
| T = 0,8 | 79,4 | 79,1 | 79,2 | 5,0 | 5,3 | 5,0 |
| T = 1,0 | 69,3 | 69,3 | 69,3 | 5,3 | 5,3 | 6,0 |
| T = 1,5 | 42,6 | 37,7 | 48,0 | 4,3 | 4,0 | 3,3 |
| T = 2,0 | 18,1 | 23,4 | 23,4 | 3,0 | 3,0 | 3,7 |
| T = 1,0, top-k = 5 | 75,7 | 78,2 | 73,7 | 4,0 | 5,7 | 5,7 |
| T = 1,0, top-p = 0,9 | 85,4 | 85,4 | 89,7 | 4,0 | 4,0 | 4,7 |

Wartości dla próbkowania to średnie z trzech ziaren, a powtórzenie podano w znakach. Poniżej znajdują się wygenerowane kontynuacje krótkiego początku zgodnego z korpusem, a znak ↵ oznacza nową linię.

| Ustawienie | Ziarno | Wygenerowana kontynuacja (fragment) |
|---|---|---|
| greedy | - | „podniósł się z niej w tym miejscu i podniósł się z niej w tym miejscu i podniósł się…” |
| T = 0,3 | 0 | „kobieta tak szczególnego sposób bardzo powozu i zamiast podobny do sklepu nie ma podobny do sklepu…” |
| T = 0,8 | 2 | „wszyscy na czego swej zjeżdża na lokające rękę…↵↵— I kupiła jak słonem?” |
| T = 1,0 | 1 | „oszczędny…↵↵— O, nie ma promeczą. Na wytężącej boficyni, szlachetne chciało z panią przyszłym…” |
| T = 1,5 | 0 | „którę procsąszegówki.↵↵Tropferków wytępiali, dziki nieszczęśliwe kopyt…” |
| T = 2,0 | 0 | „którę prybo, Ach, Xdział Jefnek?… Frympero u dzikrenówi!…” |
| T = 1,0, top-k = 5 | 0 | „nadzwyczyć go nogi…↵↵— Ty, panie… Patrzego — mówił dalskie kobiety. — Pani Meliton…” |
| T = 1,0, top-p = 0,9 | 1 | „oszczędnym furman.↵↵„Nie może?”.↵↵Na wydobycia bowiem do siebie nagle zapomniał się ze swojej rękawiczki…” |

### Krótki i długi początek

| Ustawienie i ziarno | Kontynuacja krótkiego początku | Kontynuacja długiego początku |
|---|---|---|
| T = 0,8, ziarno 1 | „pukłania infakiem.↵↵„Nic nie może to wstępą na boficzkowania.” | „pukłania infakiem chodzi i młody chora tego na boficzkowania.” |
| T = 0,8, ziarno 2 | „wszyscy na czego swej zjeżdża na lokające rękę…” | „wszyscy ludzkości wytchami, jeżeli nie wiedziała na zaufana. Pan Ignacy zanieprzeczy panny Izabeli…” |
| T = 1,0, top-p = 0,9, ziarno 1 | „oszczędnym furman.↵↵„Nie może?”.” | „oszczędnym furman.↵↵„Nie może?”.” (identyczna kontynuacja) |
| T = 1,0, top-p = 0,9, ziarno 2 | „wszyscy na czego swej zachowy cielmowanym rękę.” | „wszyscy na czego swej słońcem chodzić na salonialnej kupiła. Pan Ignacy zaraz przysiedział…” |

Z 22 par kontynuacji krótkiego i długiego początku przy tych samych ustawieniach i ziarnach 8 jest identycznych, a pozostałe rozchodzą się po 2 do 35 znakach. Kontynuacje krótkiego początku zgodnego z korpusem i początku na inny temat są identyczne w 12 z 22 par.

### Porównanie z papuGaPT2

| Model | Parametry | Początek zgodny z korpusem | Początek na inny temat |
|---|---|---|---|
| Char-RNN | 279717 | 30 znaków | 29 znaków |
| papuGaPT2 | 124439808 | 6 tokenów BPE | 7 tokenów BPE |

| Początek i ziarno | Char-RNN (T = 1,0, top-p = 0,9) | papuGaPT2 (T = 1,0, top-p = 0,9) |
|---|---|---|
| zgodny z korpusem, ziarno 0 | „której gorszym odważając się do nas takie tym zakrystii — rzekł z powtórzył się ze swego mieszkania…” | „za ladą przywitała go ta śmieszna kobieta, która szła mu krok w krok. Gdy wyszedł z tejże, chłopiec spytał „Mamo, gdzie kupiłem mięso?’…” |
| zgodny z korpusem, ziarno 2 | „wszyscy na czego swej zachowy cielmowanym rękę. Koletki mówiła…” | „położył się na łóżku. Trzy godziny później wstąpiły na miejsce pożaru.” |
| inny temat, ziarno 0 | „której gorszym odważając się do nas takie tym zakrystii…” (tak samo jak dla początku z korpusu) | „wykonał kilka nieoznakowanych manewrów.↵Wnętrze auta okazało się nieco powolne i podupadło.” |
| inny temat, ziarno 2 | „wszyscy na czego swej zachowy cielmowanym rękę…” (tak samo jak dla początku z korpusu) | „skakał na hamowni... http://blogerzy.com/…↵A ja jestem z Krakowa i nie pamiętam kiedy ostatnio jechałem…” |

## 4. Analiza i interpretacja

Greedy dla wszystkich początków wpada w pętlę „podniósł się z niej w tym miejscu i” (powtórzenie 114 znaków). Przy T = 0,3 słowa są prawie zawsze poprawne (94 do 97%), ale model powtarza zwroty, np. „podobny do sklepu”, i myli składnię („kobieta tak szczególnego sposób”). Przy T = 0,8 i 1,0 pojawiają się dialogi i postacie z powieści, ale też wymyślone słowa, np. „promeczą” (69 do 79% znanych słów). Przy T = 1,5 przeważają słowa nieistniejące, a T = 2,0 rozbija budowę słów i wprowadza rzadkie znaki z ogona rozkładu (6 liter X i 3 cyfry w dziewięciu próbkach wobec jednego X przy T = 1,5). Filtry poprawiły pisownię względem T = 1,0 bez filtra (69,3%), top-k do 74 do 78%, a top-p do 85 do 90%. To samo ziarno daje podobne początki przy różnych temperaturach (np. „której” przy T = 1,0 i „którę” przy T = 1,5 i 2,0), bo ustala liczby losowe, a temperatura decyduje, jak daleko w ogon rozkładu sięgają wybory.

Dodatkowy kontekst długiego początku nie pomógł utrzymać tematu. Żadna kontynuacja nie nawiązuje do wieczoru ani latarni, a różnice w odsetku poprawnych słów są niejednoznaczne (89,7 wobec 85,4% przy top-p, ale 94,2 wobec 97,4% przy T = 0,3). Identyczne kontynuacje przy tym samym ziarnie oznaczają, że rozkłady następnego znaku po obu początkach były prawie takie same. Po „Kierowca włączył nawigację i ” model w 12 z 22 prób wygenerował to samo co po „Pan Ignacy wszedł do sklepu i ”, choć oba początki mają wspólne tylko zakończenie „ i ”. Reaguje więc głównie na ostatnie znaki i nie podejmuje nowego tematu.

papuGaPT2 pisze poprawnymi słowami i rozwija temat, np. po początku o nawigacji opisuje manewry i wnętrze auta. Zdarzają mu się jednak niespójności („położył się na łóżku. Trzy godziny później wstąpiły na miejsce pożaru”), pisze współczesną polszczyzną zamiast stylu Prusa, a w jednej próbce wstawił adres strony internetowej, co jest śladem danych z internetu. Różnice wynikają ze skali (ok. 445 razy więcej parametrów), z danych (polska część korpusu OSCAR wobec 657 tys. znaków jednej powieści) i z tokenizacji. Char-RNN składa słowa znak po znaku, a papuGaPT2 dostaje początek jako 6 lub 7 tokenów BPE i generuje całe fragmenty słów.

## 5. Wnioski

Niska temperatura i greedy dają poprawne słowa kosztem powtórzeń i pętli, a temperatura 1,5 i wyższa psuje pisownię (37,7 do 48,0% słów z treningu przy T = 1,5 i 18,1 do 23,4% przy T = 2,0). Dodatkowy kontekst długiego początku nie zmienił tematu kontynuacji, a w 12 z 22 prób model wygenerował ten sam tekst po początku z korpusu i po początku na inny temat, więc w praktyce opiera się na kilku ostatnich znakach. papuGaPT2 generuje poprawną polszczyznę i trzyma się tematu, ale nie naśladuje stylu „Lalki” i też zdarzają mu się niespójności. Do generowania tekstu własnym modelem najlepiej nadaje się T = 1,0 z top-p = 0,9, bo przy krótkich powtórzeniach (ok. 4 do 5 znaków) daje najwięcej poprawnych słów spośród ustawień z losowaniem (85 do 90%) i zachowuje dialogi oraz interpunkcję powieści.
