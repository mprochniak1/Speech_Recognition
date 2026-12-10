# Sprawozdanie - Laboratorium 9

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy

**Zajęcia nr / temat:** 9 - Klasyfikacja tekstu i analiza sentymentu

**Autor / grupa:** Maciej Próchniak / Gr. 3

**Data:** 10.12.2026

## 1. Cel ćwiczenia

Sprawdzenie, czy model domenowy dla finansów lepiej rozpoznaje sentyment w swojej domenie niż poza nią, w porównaniu z polskim modelem odniesienia ocenianym na tych samych zdaniach.

## 2. Metoda i implementacja

Użyto transformers (pipeline sentiment-analysis), scikit-learn, pandas i matplotlib w Colabie.

Przygotowano 30 krótkich zdań, 15 ogólnych z codziennych sytuacji (restauracja, zakupy, komunikacja, mieszkanie) i 15 w stylu wiadomości o spółkach, po 5 z każdej klasy w obu częściach. Etykiety przypisano ręcznie przed uruchomieniem modeli. Wśród zdań jest 7 trudniejszych (4 ogólne i 3 finansowe) z negacją (2), ironią (1), oceną pośrednią (2) oraz pochwałą połączoną z krytyką (2).

Opinię mieszaną oznaczano według oceny, która przeważa, zwykle tej po „ale” albo dotyczącej ważniejszej sprawy. W części ogólnej oceniano z perspektywy autora, a w finansowej według tego, czy informacja jest korzystna, obojętna czy niekorzystna dla spółki.

Modelem odniesienia był Voicelab/herbert-base-cased-sentiment (dostrojony na recenzjach i danych własnych), a domenowym bardsai/finance-sentiment-pl-base (dostrojony na przetłumaczonym zbiorze Financial PhraseBank), oba oparte na HerBERT. Modele zwracają te same nazwy klas w innej kolejności indeksów (Voicelab 0 negative, 1 neutral, 2 positive, a bardsai odwrotnie), więc predykcje mapowano na polskie klasy według nazwy. Dla obu modeli policzono accuracy, macro-F1, macierz pomyłek (etykiety ręczne w wierszach, predykcje w kolumnach, kolejność pozytywny, neutralny, negatywny) oraz precision, recall i F1 klas przez classification_report.

Kod. Cały kod znajduje się w pliku lab9_Maciej_Próchniak.ipynb w repozytorium:

https://github.com/mprochniak1/Speech_Recognition/tree/main/Lab9

## 3. Wyniki

### Zdania i predykcje

| Nr | Zdanie | Część | Etykieta | Voicelab | bardsai | Trudność |
|---|---|---|---|---|---|---|
| 1 | Obsługa w tej restauracji była miła i szybka. | ogólna | pozytywny | pozytywny | pozytywny | - |
| 2 | Nowy rower świetnie sprawdza się na długich trasach. | ogólna | pozytywny | pozytywny | pozytywny | - |
| 3 | Szkolenie z pierwszej pomocy bardzo mi się przydało. | ogólna | pozytywny | pozytywny | pozytywny | - |
| 4 | Nie spodziewałem się, że ten film będzie aż tak dobry. | ogólna | pozytywny | pozytywny | pozytywny | negacja |
| 5 | Hotel był trochę daleko od centrum, ale pokoje i śniadania były znakomite. | ogólna | pozytywny | pozytywny | neutralny | pochwała i krytyka |
| 6 | Autobus numer 18 odjeżdża z przystanku co dwadzieścia minut. | ogólna | neutralny | negatywny | neutralny | - |
| 7 | Sklep jest otwarty od poniedziałku do soboty. | ogólna | neutralny | pozytywny | neutralny | - |
| 8 | W paczce znajduje się ładowarka i instrukcja obsługi. | ogólna | neutralny | pozytywny | neutralny | - |
| 9 | Spotkanie z wychowawcą odbędzie się w czwartek o siedemnastej. | ogólna | neutralny | neutralny | neutralny | - |
| 10 | Nowa biblioteka powstanie przy ulicy Szkolnej. | ogólna | neutralny | pozytywny | neutralny | - |
| 11 | Kurier zgubił moją przesyłkę i nikt nie odbiera telefonu. | ogólna | negatywny | negatywny | neutralny | - |
| 12 | Bateria w laptopie wytrzymuje tylko dwie godziny. | ogólna | negatywny | negatywny | neutralny | ocena pośrednia |
| 13 | Super, w nowym mieszkaniu znowu nie ma ciepłej wody. | ogólna | negatywny | pozytywny | neutralny | ironia |
| 14 | Jedzenie było zimne, a kelner niemiły. | ogólna | negatywny | negatywny | negatywny | - |
| 15 | Nie polecam tej siłowni, sprzęt jest ciągle zepsuty. | ogólna | negatywny | negatywny | negatywny | - |
| 16 | Zysk netto spółki wzrósł w trzecim kwartale o 25 procent. | finanse | pozytywny | pozytywny | pozytywny | - |
| 17 | Bank podniósł prognozę przychodów na cały rok. | finanse | pozytywny | neutralny | neutralny | - |
| 18 | Akcje producenta gier zyskały po ogłoszeniu rekordowej sprzedaży. | finanse | pozytywny | pozytywny | pozytywny | - |
| 19 | Spółka nie musiała tworzyć dodatkowych rezerw na kredyty. | finanse | pozytywny | pozytywny | neutralny | negacja |
| 20 | Spółka spłaciła połowę zadłużenia przed terminem. | finanse | pozytywny | negatywny | neutralny | - |
| 21 | Walne zgromadzenie akcjonariuszy odbędzie się 15 czerwca. | finanse | neutralny | neutralny | neutralny | - |
| 22 | Spółka opublikuje raport roczny pod koniec marca. | finanse | neutralny | neutralny | neutralny | - |
| 23 | Kurs akcji zamknął dzień bez zmian. | finanse | neutralny | neutralny | neutralny | - |
| 24 | Zarząd spółki składa się z czterech osób. | finanse | neutralny | neutralny | neutralny | - |
| 25 | Spółka przeniosła siedzibę z Krakowa do Warszawy. | finanse | neutralny | pozytywny | neutralny | - |
| 26 | Spółka odnotowała stratę netto w wysokości 40 milionów złotych. | finanse | negatywny | negatywny | negatywny | - |
| 27 | Agencja ratingowa obniżyła ocenę wiarygodności kredytowej banku. | finanse | negatywny | neutralny | negatywny | - |
| 28 | Zarząd odwołał wypłatę dywidendy z powodu słabych wyników. | finanse | negatywny | neutralny | negatywny | - |
| 29 | Przychody wzrosły nieznacznie, ale spółka po raz pierwszy od dekady zanotowała stratę. | finanse | negatywny | negatywny | pozytywny | pochwała i krytyka |
| 30 | Spółka sprzedała w kwartale zaledwie 200 mieszkań, choć planowała tysiąc. | finanse | negatywny | negatywny | neutralny | ocena pośrednia |

### Cały zbiór

| Model | Trafienia | Accuracy | Macro-F1 |
|---|---|---|---|
| Voicelab | 20/30 | 0,667 | 0,663 |
| bardsai finanse | 21/30 | 0,700 | 0,696 |

![Macierze pomyłek obu modeli na całym zbiorze](macierze_pomylek.png)

| Voicelab (wiersze etykieta, kolumny predykcja) | pozytywny | neutralny | negatywny |
|---|---|---|---|
| pozytywny | 8 | 1 | 1 |
| neutralny | 4 | 5 | 1 |
| negatywny | 1 | 2 | 7 |

| bardsai finanse (wiersze etykieta, kolumny predykcja) | pozytywny | neutralny | negatywny |
|---|---|---|---|
| pozytywny | 6 | 4 | 0 |
| neutralny | 0 | 10 | 0 |
| negatywny | 1 | 4 | 5 |

| Klasa | Voicelab precision | Voicelab recall | Voicelab F1 | bardsai precision | bardsai recall | bardsai F1 |
|---|---|---|---|---|---|---|
| pozytywny | 0,615 | 0,800 | 0,696 | 0,857 | 0,600 | 0,706 |
| neutralny | 0,625 | 0,500 | 0,556 | 0,556 | 1,000 | 0,714 |
| negatywny | 0,778 | 0,700 | 0,737 | 1,000 | 0,500 | 0,667 |

### Części zbioru

| Część | Model | Trafienia | Accuracy | Macro-F1 |
|---|---|---|---|---|
| ogólna | Voicelab | 10/15 | 0,667 | 0,616 |
| ogólna | bardsai finanse | 11/15 | 0,733 | 0,725 |
| finanse | Voicelab | 10/15 | 0,667 | 0,667 |
| finanse | bardsai finanse | 10/15 | 0,667 | 0,655 |

### Przypadki błędne i rozbieżne

| Nr | Zdanie | Etykieta | Voicelab | bardsai | Możliwa przyczyna |
|---|---|---|---|---|---|
| 13 | Super, w nowym mieszkaniu znowu nie ma ciepłej wody. | negatywny | pozytywny (0,825) | neutralny (1,000) | ironia, Voicelab odczytuje „Super” dosłownie |
| 29 | Przychody wzrosły nieznacznie, ale spółka po raz pierwszy od dekady zanotowała stratę. | negatywny | negatywny (0,550) | pozytywny (1,000) | bardsai reaguje na „przychody wzrosły” i pomija drugą część zdania |
| 20 | Spółka spłaciła połowę zadłużenia przed terminem. | pozytywny | negatywny (0,851) | neutralny (1,000) | słowo „zadłużenie” kojarzy się negatywnie, a korzyść wynika dopiero z wnioskowania |
| 27 | Agencja ratingowa obniżyła ocenę wiarygodności kredytowej banku. | negatywny | neutralny (0,787) | negatywny (1,000) | znaczenie obniżki ratingu zna tylko model finansowy |
| 8 | W paczce znajduje się ładowarka i instrukcja obsługi. | neutralny | pozytywny (0,980) | neutralny (1,000) | w recenzjach taki opis zestawu często towarzyszy pochwale |

W nawiasach podano score przewidzianej klasy. Oba modele pomyliły się jednocześnie tylko w trzech zdaniach (13, 17 i 20), a ich predykcje różnią się w 15 zdaniach.

## 4. Analiza i interpretacja

Na całym zbiorze model finansowy trafił 21 zdań, a Voicelab 20, czyli różnica to jedno zdanie (ok. 3,3 punktu procentowego). Modele mylą jednak inne klasy. Voicelab uznaje rzeczowe informacje za pozytywne (4 z 10 neutralnych, np. zdanie 8) i nie rozpoznaje części negatywnych wiadomości finansowych (zdania 27 i 28). Model finansowy przewidział klasę neutralną w 18 z 30 zdań, więc ma recall 1,0 dla neutralnych, ale tylko 0,6 dla pozytywnych i 0,5 dla negatywnych. Prawie wszystkie jego decyzje mają score około 1,0, także błędne, a Voicelab przy niepewnych zdaniach daje niższe wartości, np. 0,550 dla zdania 29.

W części finansowej oba modele trafiły po 10 z 15 zdań, a macro-F1 modelu domenowego jest nieco niższe (0,655 wobec 0,667), więc na tej próbce specjalizacja nie dała przewagi. Model finansowy poprawnie ocenił obniżkę ratingu i odwołanie dywidendy, ale korzystne informacje wymagające wnioskowania (zdania 17, 19 i 20) uznał za neutralne. W części ogólnej wypadł lepiej (11 wobec 10 trafień), bo poprawnie ocenił wszystkie neutralne zdania, choć dwie skargi klientów (zdania 11 i 12) uznał za neutralne. Jedno trafienie w 15 zdaniach to ok. 6,7 punktu procentowego, więc różnice rzędu jednego zdania mieszczą się w przypadkowości tak małej próbki.

Voicelab ocenił poprawnie 6 z 7 trudnych zdań i pomylił się tylko przy ironii, a model finansowy trafił 1 z 7. W pozostałych 23 zdaniach jest odwrotnie (20 trafień modelu finansowego wobec 14 dla Voicelab). Recenzje zawierają negacje, oceny pośrednie i opinie mieszane, a wiadomości finansowe są prostymi zdaniami rzeczowymi, więc model domenowy dobrze radzi sobie z typowymi sformułowaniami, a gorzej z niejednoznacznymi.

## 5. Wnioski

Na całym zbiorze model finansowy wypadł nieco lepiej niż Voicelab (accuracy 0,700 wobec 0,667, macro-F1 0,696 wobec 0,663), ale różnica to jedno zdanie. W części finansowej oba trafiły po 10 z 15 zdań, więc specjalizacja nie poprawiła wyniku w swojej domenie, a model domenowy był lepszy w części ogólnej dzięki zdaniom neutralnym. Model finansowy nadużywa klasy neutralnej i myli się na trudnych zdaniach (1 z 7), a Voicelab rozpoznaje negację i ocenę pośrednią, ale uznaje fakty za pozytywne i nie rozpoznaje ironii. Przy 15 zdaniach na część wnioski są ostrożne, a pewniejsze porównanie wymagałoby większego zbioru, zwłaszcza zdań finansowych z oceną pośrednią.
