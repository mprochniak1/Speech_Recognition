# Sprawozdanie - Laboratorium 6

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy

**Zajęcia nr / temat:** 6 - Przygotowanie danych dla Char-RNN (projekt generacyjny, część 1)

**Autor / grupa:** Maciej Próchniak / Gr. 3

**Data:** 01.12.2026

## 1. Cel ćwiczenia

Przygotowanie danych z polskiego korpusu do przewidywania następnego znaku przez Char-RNN oraz sprawdzenie, jak długość okna SEKW wpływa na liczbę par wejście-cel w zbiorach treningowym, walidacyjnym i testowym.

## 2. Metoda i implementacja

Użyto modułów re i unicodedata, PyTorcha (Dataset, DataLoader), NumPy i matplotlib.

Korpus to I tom powieści „Lalka” Bolesława Prusa w formacie TXT z serwisu Wolne Lektury (https://wolnelektury.pl/media/book/txt/lalka-tom-pierwszy.txt). Utwór jest w domenie publicznej, więc można go swobodnie wykorzystywać. To powieść realistyczna z końca XIX wieku z narracją trzecioosobową, dużą liczbą dialogów i rozdziałami „Pamiętnik starego subiekta” pisanymi w pierwszej osobie. Wybrano ją, bo jako jeden długi tekst daje dużo przykładów polskiej pisowni, odmiany wyrazów i interpunkcji.

Tekst odczytano jako UTF-8 i oczyszczono w sześciu krokach pokazanych w tabeli.

| Krok | Liczba znaków | Zmiana |
|---|---|---|
| pobrany plik | 784082 | - |
| normalizacja Unicode NFC | 784082 | 0 |
| zamiana końców linii \r\n na \n | 774231 | -9851 |
| usunięcie stopki serwisu od linii ----- (licencja, wydawca, ISBN) | 772698 | -1533 |
| usunięcie nagłówka przed rozdziałem I (autor, tytuł, ISBN, „Tom I”) | 772639 | -59 |
| usunięcie gwiazdek oznaczających wyróżnione słowa | 772543 | -96 |
| zamiana 3 i więcej końców linii na 2 | 772483 | -60 |

Wielkość liter, interpunkcję i akapity zachowano. W oczyszczonym tekście nie ma znaków U+FFFD, śladów złego dekodowania ani resztek stopki, a polskie litery są zachowane. Poniżej znajduje się początek tekstu po oczyszczeniu.

„I. Jak wygląda firma J. Mincel i S. Wokulski przez szkło butelek? W początkach roku 1878, kiedy świat polityczny zajmował się pokojem san-stefańskim, wyborem nowego papieża albo szansami europejskiej wojny…”

Przed tworzeniem okien tekst podzielono na granicach rozdziałów. Trening to rozdziały I-XVIII, walidacja rozdział XIX, a test rozdział XX (ok. 85/8/7%). Cięcie między rozdziałami nie przerywa zdań, a walidacja i test mają po ponad 54 tys. znaków, co wystarcza do utworzenia okien.

Słownik zbudowano na treningu (100 znaków) i dodano jedno ID dla znaków spoza słownika, więc V = 101. Każdy zbiór ma osobny Dataset, więc okna nie przechodzą przez granice zbiorów. Ustawiono SEKW = 40, batch 32 i krok okna 1. Trening jest tasowany i ma drop_last, a walidacja i test nie. W eksperymencie porównano SEKW = 10, 40, 100 i 400.

Kod. Cały kod znajduje się w pliku lab6_Maciej_Próchniak.ipynb w repozytorium:

https://github.com/mprochniak1/Speech_Recognition/tree/main/Lab6

## 3. Wyniki

### Podział i liczebności

| Zbiór | Rozdziały | Liczba znaków | Udział w korpusie | Różne znaki | Pary (SEKW = 40) | Batche |
|---|---|---|---|---|---|---|
| trening | I-XVIII | 657253 | 85,08% | 100 | 657213 | 20537 |
| walidacja | XIX | 60836 | 7,88% | 74 | 60796 | 1900 |
| test | XX | 54394 | 7,04% | 81 | 54354 | 1699 |
| razem | I-XX | 772483 | 100% | 100 | - | - |

### Kontrola danych

Rozmiar słownika to V = 101. W walidacji i teście nie ma żadnego znaku spoza słownika, więc ID 100 nie wystąpiło w danych.

Fragment „W początkach roku 1878, kiedy świat polityczny zaj” zakodowano i odkodowano bez zmian. Początek „W początkach” daje ID [44, 1, 63, 62, 50, 73, 83, 67, 58, 48, 50, 55], gdzie oba c mają ID 50. Odkodowanie całych zakodowanych zbiorów odtwarza każdy z nich znak w znak.

| Zbiór | Kształt X i Y | Zakres ID w batchu | Wejście (pierwszy wiersz batcha) | Cel | Początek pary w zbiorze |
|---|---|---|---|---|---|
| trening | [32, 40] | 0-99 | 'i Oberman do opuszczenia sklepu. Lecz gd' | ' Oberman do opuszczenia sklepu. Lecz gdy' | znak 558584 |
| walidacja | [32, 40] | 0-94 | 'XIX. Pierwsze ostrzeżenie\n\nByła pierwsza' | 'IX. Pierwsze ostrzeżenie\n\nByła pierwsza ' | znak 0 |
| test | [32, 40] | 0-99 | 'XX. Pamiętnik starego subiekta\n\n…I wyjec' | 'X. Pamiętnik starego subiekta\n\n…I wyjech' | znak 0 |

We wszystkich zbiorach tensory mają typ int64, ID mieszczą się w zakresie 0-100, a cel jest wejściem przesuniętym o jeden znak we wszystkich 32 wierszach batcha. Każdą parę odnaleziono w tekście źródłowym, a ostatni znak celu (y, spacja i h) jest równy znakowi źródła tuż za oknem wejścia.

### Najczęstsze znaki w treningu

![30 najczęstszych znaków w zbiorze treningowym](czestosc_znakow.png)

Najczęstsze są spacja (15,21%), a (7,14%), i (6,84%), e (5,98%) i o (5,50%). 30 najczęstszych znaków to 94,22% zbioru treningowego.

### Wpływ długości okna

| SEKW | Pary - trening | Pary - walidacja | Pary - test | Batche - trening | Pozycje celu w treningu [mln] |
|---|---|---|---|---|---|
| 10 | 657243 | 60826 | 54384 | 20538 | 6,57 |
| 40 | 657213 | 60796 | 54354 | 20537 | 26,29 |
| 100 | 657153 | 60736 | 54294 | 20536 | 65,72 |
| 400 | 656853 | 60436 | 53994 | 20526 | 262,74 |

![Liczba par w zależności od SEKW w trzech zbiorach](pary_sekw.png)

## 4. Analiza i interpretacja

Czyszczenie usunęło 11599 znaków (ok. 1,5% pliku), z czego 9851 to znaki \r, a resztę stanowią stopka, nagłówek, gwiazdki i nadmiarowe puste linie. Walidacja i test mają mniej różnych znaków niż trening (74 i 81 wobec 100), ale wszystkie należą do słownika, więc ID dla znaków spoza słownika nie zostało użyte. Przyda się dopiero przy generowaniu tekstu, jeśli w tekście startowym pojawi się nowy znak. Test to jeden rozdział pisany w pierwszej osobie, ale ten sam styl mają rozdziały III i X z treningu, zatytułowane tak samo.

Spacja to 15,21% treningu, a 30 najczęstszych znaków pokrywa 94,22% tekstu. Pozostałe 70 znaków, m.in. cyfry, wielkie litery i litery z obcych wyrazów (à, ç, é, ö, ü), daje razem tylko 5,78%, więc model zobaczy je w niewielu przykładach. Wśród 30 najczęstszych są też przecinek, kropka i nowa linia, więc model musi przewidywać również interpunkcję i podział na akapity.

Przy kroku 1 zbiór o długości N daje N - SEKW par, więc wydłużenie okna z 10 do 400 zabiera w każdym zbiorze dokładnie 390 par. W treningu to 0,06%, w walidacji 0,64%, a w teście 0,72%. Liczba batchy treningowych spada tylko z 20538 do 20526, a osie Y na wykresie nie zaczynają się od zera, więc spadek wygląda na większy, niż jest. Długość okna zmienia przede wszystkim koszt epoki, bo liczba pozycji, w których model przewiduje następny znak, rośnie z 6,57 do 262,74 mln, czyli 40 razy. Sąsiednie okna dzielą SEKW - 1 znaków, więc przy dłuższym oknie ten sam tekst jest przewidywany wielokrotnie.

## 5. Wnioski

Po oczyszczeniu korpus ma 772483 znaków samej treści powieści, a podział na granicach rozdziałów (85,08%, 7,88% i 7,04%) daje rozłączne zbiory, między którymi nie przechodzą żadne okna. Słownik 101 znaków z treningu pokrywa w całości walidację i test, a kontrola batchy potwierdziła kształt [32, 40], zakres ID i przesunięcie celu o jeden znak. Wydłużenie okna z 10 do 400 zmniejsza liczbę par tylko o 390 w każdym zbiorze, ale zwiększa liczbę przewidywanych pozycji 40 razy, więc na laboratorium 7 wybór SEKW będzie kompromisem między kontekstem a czasem epoki. Bardziej reprezentatywną ocenę mógłby dać większy korpus, np. oba tomy, albo walidacja i test złożone z kilku rozdziałów.
