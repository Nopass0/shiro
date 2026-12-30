# Происхождение данных, компонентов и весов

* [OS-Copilot, OS-Atlas](https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data), Apache-2.0 по карточке. Использованы подписи Windows и координаты. Обратная задача с автоматически составленным запросом не эквивалентна полноценному тесту агента.
* [OS-Copilot, ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2), Apache-2.0 по карточке. Зарезервирован для оценки.
* [Yash Jain, Web UI Elements Dataset](https://huggingface.co/datasets/YashJain/UI-Elements-Detection-Dataset), Apache-2.0 по карточке. Разметка YOLO и изображения. Снимки сайтов не включены в репозиторий.
* [Ilya Gusev, ru_turbo_alpaca](https://huggingface.co/datasets/IlyaGusev/ru_turbo_alpaca) и [ru_turbo_saiga](https://huggingface.co/datasets/IlyaGusev/ru_turbo_saiga), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Изменения включают фильтрацию, выбор первого обмена репликами, дедупликацию, добавление системного сообщения и токенизацию.
* [Denis Petrov, Russian instructions dataset for conversational agents, 2023](https://huggingface.co/datasets/Den4ikAI/russian_instructions_2), MIT по карточке. Отобраны короткие вопросы и ответы. Публичные датасеты могут содержать фактические ошибки и смещения. Они не являются проверенной энциклопедией.
* [Zhou et al., dLLM](https://arxiv.org/abs/2602.22661), [веса MDLM на базе Qwen3-0.6B](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1/tree/c8d24a3f4adaeef46881b450e1bf7d1005203bd7), Apache-2.0. Только safetensors и словарь, без исполнения удалённого Python. Адаптер Shiro и код инференса реализованы отдельно. Базовая модель от [Qwen](https://huggingface.co/Qwen/Qwen3-0.6B).
* Собственные диалоги, задачи, последовательности действий и аугментации находятся в `data/dialogue.tsv`, `shira/examples.py` и `shira/corpus.py`. Фиксированные ревизии и контрольные суммы внешних источников указаны в `scripts/get_data.py` и `shira/text_codec.py`.

Указанные лицензии относятся к соответствующим компонентам. Знаки и содержимое сторонних интерфейсов принадлежат их правообладателям.

## Справка по работе с компьютером

В [таблице](data/windows_help.tsv) приведены собственные русские инструкции и вопросы. Технические факты сверялись со справкой Microsoft и Google. [Идентификаторы материалов и адреса](data/windows_help_sources.json) соответствуют второму полю каждой строки. Веса дополнительной сети получены на авторских парах, для смысла вопросов используется [RuBERT Tiny Turbo](https://huggingface.co/sergeyzh/rubert-tiny-turbo/tree/93769a3baad2b037e5c2e4312fccf6bcfe082bf1). Разбор лицензий предобученных компонентов хранится в [документации сборки](docs/windows-package.md).

## Вопросы к документам

Второй этап чтения использует отдельные сети для коротких записей, свободного текста и проверки полей. Базовый энкодер [sergeyzh/rubert-tiny-turbo](https://huggingface.co/sergeyzh/rubert-tiny-turbo/tree/93769a3baad2b037e5c2e4312fccf6bcfe082bf1) дообучен на разметке TyDi и собственных русских примерах. В эксперименте переноса также использован [Den4ikAI/rubert-tiny-squad](https://huggingface.co/Den4ikAI/rubert-tiny-squad/tree/b6d676af5c3b425f05068396e9778bf89d059835), MIT по карточке модели. Словарь сверяется по всем 83 828 позициям. Условия исходного корпуса этого автора в карточке не конкретизированы. Мы не получаем его данные и не знаем, какие вопросы могла ранее видеть эта инициализация. В опубликованной сети изменены входные веса, проекции и выходная голова. Самостоятельные формулировки для обучения проверки полей сохранены в [таблице](data/reader_fields.tsv) и двух генераторах [записей](bench/span_events.py) и [проектов](bench/span_office.py). Пользовательские документы в обучение и отчёты не попадают.

[TyDi QA GoldP, Clark et al., 2020](https://github.com/google-research-datasets/tydiqa), [статья в TACL](https://aclanthology.org/2020.tacl-1.30/), [публичная версия данных](https://huggingface.co/datasets/google-research-datasets/tydiqa/tree/da78f23f9119363459acbaf46bf89426ff26c259/secondary_task). Для пяти небольших сетей поиска использована русская часть secondary_task с нормализацией пробелов и разделением по статьям. Разметка проекта под Apache 2.0. Тексты статей принадлежат [участникам Википедии](https://ru.wikipedia.org/), исходные тексты на условиях [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Тексты, вопросы и ответы из коллекции не включены в репозиторий и приложение. Дополнительные строки, имена и деловые запросы созданы для этого проекта. [Разбиение, метрики и воспроизведение](docs/reader.md). Для [выбора пауз в длинной речи](reports/voice_boundaries_fit.json) использовали также 6 297 фраз русской части train с разметкой запятых. Текст XQuAD и FLEURS служил независимой проверкой.

## Спектральный профиль голоса

Веса [voice_tint.npz](models/voice_tint.npz) оценены на 128 обучающих записях вымышленного голоса из раздела direct исходного набора cl15. Ещё 19 и 14 записей зарезервированы для настройки и проверки. Веса описывают небольшие поправки спектра в 18 диапазонах. Обучение обходится без пользовательских записей с микрофона. [Метод и результаты](docs/voice-quality.md#спектральный-профиль-и-защита-основного-тона) и [сводка обучения](reports/voice_tint_fit.json).

## Слух

* [VocalSound, Yuan Gong, Jin Yu и James Glass, ICASSP 2022](https://github.com/YuanGongND/vocalsound), [публикация](https://arxiv.org/abs/2205.03433), [использованный архив](https://huggingface.co/datasets/YuxinXie/VocalSound/tree/dad0fcfa060d5291948f23fad33117068b28e121). Условия [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Для модели `models/vocal-events.npz` записи приведены к 16 кГц и преобразованы в числовые признаки, исключены дубликаты и неинформативные фрагменты. Коэффициенты этой обученной сети и её пороги выпущены под [CC BY-SA 4.0](models/licenses/VocalSound-CC-BY-SA-4.0.txt). Аудиозаписи и кэш не распространяются. Текст лицензии включён в пакет.
* [DEMAND, Joachim Thiemann, Nobutaka Ito и Emmanuel Vincent](https://doi.org/10.5281/zenodo.1227121), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Из 12 записей по 5 минут взят один канал на комнату или уличную сцену, без пересечения сцен между обучением, настройкой и проверкой. В репозиторий включён [перечень каналов](data/manifests/demand-first.json) с контрольными суммами. Записи не распространяются.
* [YAMNet, Google](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet), [версия ONNX от zeropointnine](https://huggingface.co/zeropointnine/yamnet-onnx/tree/ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf), Apache 2.0. Классификатор работает поверх выходов и скрытых признаков. Исходная сеть заморожена. Также использованы перечисленные ниже ESC-10 и FLEURS.

* [T‑Tech, T‑One](https://huggingface.co/t-tech/T-one), Apache‑2.0. Используется потоковая модель распознавания русской речи в ONNX. Дополнительные модели для определения активности речи и акустических сцен — [Silero VAD](https://huggingface.co/onnx-community/silero-vad) под MIT и [YAMNet, ONNX](https://huggingface.co/zeropointnine/yamnet-onnx) под Apache‑2.0. Веса получены с привязкой к ревизиям в `scripts/get_audio.py`.
* [Conneau et al., FLEURS, 2022](https://huggingface.co/datasets/google/fleurs), CC BY 4.0. Русская часть dev использована целиком для оценки готового T‑One. Её отдельные отрезки также служат примерами отрицательного класса для двух других сетей. Обучающие, проверочные и тестовые записи этих сетей разделены. Записи и голоса людей в приложение не включены.
* [Kuzdeuov, Askat and Varol, Huseyin Atakan. Multilingual Speech Command Recognition for Voice Controlled Robots and Smart Systems, ICCAR 2025](https://huggingface.co/datasets/artur-muratov/multilingual-speech-commands-3lang-raw). Русская часть коллекции Artur Muratov, CC BY 4.0. Из 35 категорий выделены 12 команд и фоновый класс. Выполнена аугментация спектров. Разделение по дням записи не доказывает независимость говорящих.
* [Piczak, Karol J. ESC — Dataset for Environmental Sound Classification. ACM Multimedia 2015, DOI 10.1145/2733373.2806390](https://github.com/karolpiczak/ESC-50). Взяты только 400 записей подмножества ESC‑10 под [CC BY](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE), с сохранением разбиения на пять частей. Авторство отдельных записей указано в файле по ссылке. Входные данные приведены к 16 кГц, извлечены признаки YAMNet. Записи не распространяются.
[XQuAD, Artetxe, Ruder и Yogatama, 2020](https://github.com/google-deepmind/xquad), [русская часть](https://huggingface.co/datasets/google/xquad/tree/51adfef1c1287aab1d2d91b5bead9bcfb9c68583/xquad.ru), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Только итоговая оценка поиска. Для измерения нормализованы пробелы, равнозначные варианты сопоставляются по токенам. В репозитории хранятся хеш входного файла и обезличенные итоговые числа.

[Демонстрации VPT Contractor](https://huggingface.co/datasets/jxiong60/vpt-contractor/tree/692256058b478411a09adba112d8d2ada1dc6227) использованы в исследовании моторных действий. Условия получения и ограничения описаны в [карточке модели движения](docs/motion-v2.md). Репозиторий не распространяет исходные видеозаписи или игровые ресурсы.

## Голосовые запросы на стенде слалома

[Русские голоса Piper](https://huggingface.co/rhasspy/piper-voices/tree/b35e8d70c72a6e090b48d2886a80bce91d8a9593/ru/ru_RU) генерируют фразы собеседника. Наборы Denis и Dmitri указаны как CC0. Наташа основана на [SOVA-TTS](https://github.com/sovaai/sova-tts), CC BY 4.0. Текст фраз составлен для стенда. Вариации включают изменение темпа, нормализацию, передискретизацию, добавление отражения и шума. Стенд использует отдельную установку piper-tts 1.5.0. Веса Piper и его код не включены в клиент. Для независимых проверок используются также упомянутые выше русские VITS и FLEURS. [Методика и результаты](docs/race-chat.md).

## Сопоставление коротких вопросов

[Русский корпус парафразов ParaPhraser](https://paraphraser.ru/), копия
[merionum/ru_paraphraser](https://huggingface.co/datasets/merionum/ru_paraphraser/tree/43265056790b8f7c59e0139acb4be0a8dad2c8f4)
с меткой MIT в карточке набора. В [скрипте загрузки](scripts/get_pairs.py) закреплены ревизия
и две суммы SHA-256. Для первого классификатора использованы 7 227 помеченных пар
заголовков из train. На 1 924 парах test посчитаны отдельные метрики. Для второго
классификатора дополнительно взяты 720 вопросов из русской части train TyDi QA
GoldP (источник выше). Тексты этих двух внешних наборов в клиент и в репозиторий
не входят. Встроенные ответы, примеры к ним, тематические слова и две небольшие
проверки написаны для этого проекта. Подробнее в [описании](docs/answers.md).

## Распознавание с удалённого микрофона

* [Golos, SberDevices, 2021](https://huggingface.co/datasets/SberDevices/Golos), [лицензия с указанием авторства и сохранением условий](https://github.com/sberdevices/golos/blob/master/license/en_us.pdf). Для числовой проверки использован раздел farfield / test из [копии bonlime](https://huggingface.co/datasets/bonlime/golos-test/tree/ce3c06f0b17979a1d8295a1cbc73396b8e9b0040/farfield), 1 916 файлов. Временная обработка переводит монофонический float в PCM16 с исходным уровнем и нормализует регистр и пунктуацию при сравнении. Оригинальные записи, расшифровки и имена в отчёт и клиент не включены. На этих данных модель не обучается.
* [T‑One от T‑Tech](https://huggingface.co/t-tech/T-one/tree/106f3b0b32a9e107eb613312e4ebc61ff3d53926), Apache 2.0. В [отдельном варианте CPU](scripts/tone_cpu.py) 137 матричных умножений с постоянными весами заменены на динамическую квантизацию. Остальные параметры и словарь сохранены. Это преобразование весов для вывода.
* Небольшая сеть `letters.npz` обучена на указанных выше RuTurboAlpaca, RuTurboSaiga и Russian instructions dataset for conversational agents. После отбора коротких пар оставлены только последовательности русских букв, пробелы и границы фрагментов. Сырые тренировочные тексты в весах не хранятся. По результатам проверки модуль оставлен для экспериментов.

### Память о личных фактах

[Классификатор и указатели на цитаты](docs/recollect.md) инициализированы из sergeyzh/rubert-tiny-turbo. К нашему русскому генератору при обучении добавлены контрольные фразы из [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive/tree/ed58ac423a2f4121720918bf5301577edce4ffd3/ru-RU), FitzGerald и др., 2022, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Применены нормализация и разметка фонового класса, исходные разделы скачиваются отдельно. Набор data/recollect содержит вымышленные диалоги. Сеть пар вопрос/реплика recollect_pair.onnx обучена на дополнительной синтетической грамматике из bench/recollect_pairs.py. За основу взято предыдущее состояние модели чтения коротких заметок из опыта 15 в docs/memo-reader.md. Сохраняются условия базовых моделей и TyDi QA GoldP, описанные выше.

`recollect_edit.onnx` обучена из `recollect_pair` на 25 700 собственных парах с исправлениями и отменами из [генератора](bench/recollect_edits.py). Сведения об исходных весах и лицензиях приведены в предыдущем абзаце. Проверка побочных срабатываний использует русский тестовый раздел MASSIVE (CC BY 4.0) без включения этих реплик в обучение. В [опыте с голосом](reports/affective_windows.json) использованы шесть собственных текстовых сценариев и тот же голос cl15.

### Короткие разговоры

Веса `smalltalk.npz` используют общий кодировщик sergeyzh/rubert-tiny-turbo. Русские [исходные реплики](data/smalltalk.tsv), [контрасты](data/smalltalk_contrast.tsv), [фразы для ответа](data/smalltalk_lines.tsv) и правила построения планов подготовлены для Shiro. Для обучения границы применимости взяты только короткие тексты пользовательских вопросов из русской части MASSIVE, ru_turbo_alpaca, ru_turbo_saiga и Russian instructions dataset for conversational agents. Авторы и условия перечислены выше. Разделы MASSIVE train и validation использованы раздельно. В собрании векторов коротких реплик в клиенте остаются только примеры собственной разработки. На уместность посторонние вопросы автоматически не проверялись, среди них могут встречаться релевантные. Содержание отложенных разговоров не использовалось для первичного обучения.

## Подсказки для полей

Таблица [slot_words.tsv](models/slot_words.tsv) отдельно распространяется
по лицензии [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Источник слов и морфологических помет — коллектив участников
[OpenCorpora](https://opencorpora.org/dict.php), редакция 417150, через
`pymorphy3-dicts-ru 2.4.417150.4580142` и `pymorphy3 2.0.6`.
Изменения — отбор имён и географических названий в именительном падеже,
нормализация, сортировка, удаление повторов, числовая метка категории и
добавленная отметка совпадения с целым токеном RuBERT в записи с прописной
буквы. Воспроизведение через [form_lexicon.py](bench/form_lexicon.py)
с параметром `--fields-only`. Разметка не отражает частоту употребления.
В таблицу не включены контакты пользователя.

### Формы слов в заголовках столбцов

Весовые данные [office-inflect.bin](models/office-inflect.bin) и таблицы
[office-endings.bin](models/office-endings.bin),
[office-declension.bin](models/office-declension.bin) и
[office-short-roots.bin](models/office-short-roots.bin) отдельно
распространяются по [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Источник парадигм и грамматических признаков — коллектив участников
[OpenCorpora](https://opencorpora.org/dict.php), редакция 417150,
через `pymorphy3 2.0.6` и `pymorphy3-dicts-ru 2.4.417150.4580142`.
Словарь применяется при [подготовке](bench/office_inflect_data.py)
обучающих и контрольных пар и таблиц. Изменения включают отбор форм существительных,
прилагательных и глаголов, удаление имён собственных по словарным пометам,
нормализацию «ё», выбор разных основ, образование пар и [обучение](bench/train_office_inflect.py)
с округлением таблицы весов до восьми бит. Полного словаря в клиенте нет.
Веса обучены с нуля отдельно от классификатора ролей столбцов.
Для второй таблицы [выбраны переходы окончаний](bench/office_inflect_frequent.py)
по 30 или более разным основам имён существительных в обучающем разделе.
Дополнительный справочник [выделяет](bench/office_paradigms.py) четыре
грамматические категории, группирует основы с одинаковым набором форм,
хранит [сжатые префиксы](bench/office_declension.py) блоками по 16 записей.
[Таблица коротких основ](bench/office_short_roots.py) переносит общую
часть окончаний в основу в пределах одной грамматической категории.
Файлы входят в двоичный клиент с [атрибуцией и условиями](models/licenses/Office-Inflect-CC-BY-SA-3.0.txt).

### Порядок слов в названиях столбцов

[Office Order](models/office-order.bin) распространяется отдельно по
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) с
[указанием авторства](models/licenses/Office-Order-CC-BY-SA-4.0.txt).
При обучении использована разметка
[UD Russian GSD r2.17](https://github.com/UniversalDependencies/UD_Russian-GSD/tree/9acc9d677327043bd416fcc89e4b3407c620d885),
CC BY-SA 4.0, Ryan McDonald, Vitaly Nikolaev, Olga Lyashevskaya,
Google и коллектив Universal Dependencies. Исходный текст принадлежит
участникам [русской Википедии](https://ru.wikipedia.org/).
Изменения включают [извлечение](bench/office_word_order.py) связей между
определением и существительным, глаголом и дополнением, парами существительных,
оба порядка, объединение с собственными парами и [обучение](bench/train_office_order.py)
отдельной сети по длине и окончаниям. Восемь бит отведено на параметр
таблицы признаков. Веса встроены в клиент. Данные корпуса не поставляются.
Веса и разметка OpenCorpora не входят в обучение Office Order.

### Проверка диктовки отдельных значений

В [проверке на коротких словах](docs/one-value.md) используются
[копия тестовой части Golos Crowd](https://huggingface.co/datasets/bonlime/golos-test/tree/ce3c06f0b17979a1d8295a1cbc73396b8e9b0040/crowd)
и [справочник городов HFLabs](https://github.com/hflabs/city/tree/ae661bffe572880472249097c9b29c42b09650ea)
([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).
Города сопоставляются со словами из расшифровок для вычисления статистики.
В клиенте нет аудиозаписей Golos или копии этого справочника.

## Память знакомого сигнала

- Eduardo Fonseca, Xavier Favory, Jordi Pons, Frederic Font, Xavier Serra.
  [FSD50K. An Open Dataset of Human-Labeled Sound Events](https://doi.org/10.5281/zenodo.4060432),
  IEEE/ACM Transactions on Audio, Speech, and Language Processing.
  Из [фиксированной копии данных](https://huggingface.co/datasets/Fhrozen/FSD50k/tree/ccf1acaff12f3f4a4c10052dddafbb6d22152c9b)
  отобраны только 525 отдельных записей Freesound с пометкой CC0.
  Используются идентификаторы, контрольные суммы и классы в
  [манифесте](data/manifests/known_audio.json). Авторы записей разделены
  между выборками. Сами исходники в репозиторий и клиент не входят.
  Скрипт подготовки приводит звук к одному каналу 16 кГц и вырезает
  фрагменты для имитации повторного воспроизведения.
- [DEMAND](https://doi.org/10.5281/zenodo.1227121), Joachim Thiemann,
  Nobutaka Ito, Emmanuel Vincent, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  К фрагментам примешивается один канал записи акустической среды с изменённым
  уровнем. Для контроля на русской речи используется подвыборка FLEURS.
  Веса `models/known_audio.npz` обучены на числовых признаках пар фрагментов.

## Поиск закономерностей

* [ARC-AGI-1](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34), François Chollet, Apache 2.0. Только задачи из `data/training`. Из них в клиенте двенадцать примеров. Сохранены лицензия и [уведомление](data/arc/NOTICE.txt).
* [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2/tree/f3283f727488ad98fe575ea6a5ac981e4a188e49), ARC Prize, Apache 2.0. Архив `179681bc01d55810ee0e90d2717ef04b8d130496541c4853479a8d6fffa4b975`. Только проверка на 233 обучающих задачах после удаления совпадающих имён и контрольных сумм. Векторизатор и сеть на них не обучались.
* [ConceptARC](https://github.com/victorvikram/ConceptARC/tree/0e67da6af879e4bad3d7cd3c196e8d551b445725), Moskvichev, Odouard и Mitchell, MIT. Только проверка. Архив `f3208d8491528921349ba166cd954d923b9c73ba011412de48c4f03875166980`.
* [Протокол](docs/arc-flow.md), [сгенерированные пары для обучения](bench/arc_route_pairs.py) и [собственные упражнения](bench/arc_exercises.py). В клиенте упражнения доступны без подключения к сети.

## Русские черновики

[Конструкции русских реплик](bench/phrase_pairs.py), [фразы намерений](data/phrase_intent.tsv), [смешивание примеров](bench/phrase_boost.py) и [просьбы о правке](bench/phrase_gate_data.py) созданы в этом проекте. Четыре набора диалогов для разработки и проверки также синтетические. Фрагменты писем и данные микрофона пользователей в обучение не входят. Для контрастных примеров используются вопросы из тех же открытых русских источников, что в `shira.corpus.internet`. Веса `phrase_context.npz` и `phrase_gate.npz` получают входные представления общего sergeyzh/rubert-tiny-turbo. Для `phrasing.npz` веса обучены с нуля. В измерениях [голосового ввода](reports/phrase-live.json) фразы генерировались локально на cl15 и распознавались компактным T-One. В [описании эксперимента](docs/phrasing.md) разделены обучение, первая проверка и повтор после исправлений.
