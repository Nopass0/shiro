# Происхождение данных, компонентов и весов

* [OS-Copilot, OS-Atlas](https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data), Apache-2.0 по карточке. Использованы подписи Windows и координаты. Обратная задача с автоматически составленным запросом не эквивалентна полноценному тесту агента.
* [OS-Copilot, ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2), Apache-2.0 по карточке. Зарезервирован для оценки.
* [Yash Jain, Web UI Elements Dataset](https://huggingface.co/datasets/YashJain/UI-Elements-Detection-Dataset), Apache-2.0 по карточке. Разметка YOLO и изображения. Снимки сайтов не включены в репозиторий.
* [Ilya Gusev, ru_turbo_alpaca](https://huggingface.co/datasets/IlyaGusev/ru_turbo_alpaca) и [ru_turbo_saiga](https://huggingface.co/datasets/IlyaGusev/ru_turbo_saiga), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Изменения включают фильтрацию, выбор первого обмена репликами, дедупликацию, добавление системного сообщения и токенизацию.
* [Denis Petrov, Russian instructions dataset for conversational agents, 2023](https://huggingface.co/datasets/Den4ikAI/russian_instructions_2), MIT по карточке. Отобраны короткие вопросы и ответы. Публичные датасеты могут содержать фактические ошибки и смещения. Они не являются проверенной энциклопедией.
* [Zhou et al., dLLM](https://arxiv.org/abs/2602.22661), [веса MDLM на базе Qwen3-0.6B](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1/tree/c8d24a3f4adaeef46881b450e1bf7d1005203bd7), Apache-2.0. Только safetensors и словарь, без исполнения удалённого Python. Адаптер Shira и код инференса реализованы отдельно. Базовая модель от [Qwen](https://huggingface.co/Qwen/Qwen3-0.6B).
* Собственные диалоги, задачи, последовательности действий и аугментации находятся в `data/dialogue.tsv`, `shira/examples.py` и `shira/corpus.py`. Фиксированные ревизии и контрольные суммы внешних источников указаны в `scripts/get_data.py` и `shira/text_codec.py`.

Указанные лицензии относятся к соответствующим компонентам. Знаки и содержимое сторонних интерфейсов принадлежат их правообладателям.
