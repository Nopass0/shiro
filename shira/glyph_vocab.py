"""A fixed, bilingual vocabulary of visible controls. No screen annotations."""

from __future__ import annotations

from .icons import EXTRA, GLYPHS, LABELS
from .language import ALIASES

# Map canonical names to shapes in the open Fluent collection. Unlike UI labels,
# names are intentionally about appearance: one sign can have several purposes.
SHAPES = {
    **GLYPHS,
    "close": "dismiss square_dismiss",
    "minimize": "subtract line_horizontal_1",
    "maximize": "square rectangle_landscape maximize",
    "restore": "square_multiple",
    "fullscreen": "full_screen_maximize arrow_maximize arrow_maximize_top_left_bottom_right",
    "back": "arrow_left chevron_left chevron_circle_left arrow_circle_left",
    "forward": "arrow_right chevron_right chevron_circle_right arrow_circle_right",
    "reload": "arrow_clockwise arrow_sync arrow_counterclockwise arrow_sync_circle",
    "folder": "folder folder_open folder_open_vertical",
    "new tab": "tab_add tab_desktop_multiple_add",
    "history": "history clock",
    "language": "translate",
    "favorites": "star star_add bookmark star_line_horizontal_3",
    "up": "arrow_up chevron_up chevron_circle_up",
    "down": "arrow_down chevron_down chevron_circle_down",
    "volume": "speaker_2 speaker_1 speaker_0",
    "mute": "speaker_mute speaker_off",
    "info": "info info_small",
    "sort": "arrow_sort arrow_sort_down_lines text_sort_ascending text_sort_descending",
    "print": "print print_arrow",
    "camera": "camera camera_switch",
    "image": "image image_multiple",
    "video": "video filmstrip video_clip",
    "exit fullscreen": "full_screen_minimize arrow_minimize arrow_minimize_top_left_bottom_right",
    "collapse": "arrow_collapse_all chevron_double_up",
    "expand": "arrow_expand arrow_expand_all chevron_double_down",
    "leave": "arrow_exit sign_out",
    "enter": "arrow_enter arrow_enter_left",
    "stop": "stop stop_circle",
    "record": "record record_stop",
    "previous track": "previous arrow_previous",
    "next track": "next arrow_next",
    "rewind": "rewind chevron_double_left",
    "fast forward": "fast_forward chevron_double_right",
    "repeat": "arrow_repeat_all",
    "shuffle": "arrow_shuffle",
    "headphones": "headphones headset",
    "captions": "subtitles closed_caption",
    "like": "thumb_like",
    "dislike": "thumb_dislike",
    "heart": "heart",
    "rating": "star_half star_emphasis",
    "unpin": "pin_off",
    "sidebar": "panel_left panel_right panel_left_expand panel_right_expand",
    "tools": "wrench toolbox",
    "extensions": "puzzle_piece puzzle_piece_shield",
    "incognito": "incognito",
    "globe": "globe earth",
    "people": "people people_team",
    "add user": "person_add",
    "flag": "flag",
    "map": "map",
    "help desk": "person_support",
    "refresh link": "link_edit link_add",
    "dial": "phone dialpad",
    "call": "call call_outbound",
    "alarm": "clock_alarm timer",
    "emoji": "emoji emoji_smile",
    "comment": "comment comment_text comment_multiple",
    "new comment": "comment_add",
    "notes": "note notepad notebook",
    "reply all": "arrow_reply_all",
    "export": "arrow_export arrow_export_up arrow_export_ltr",
    "import": "arrow_import",
    "rename": "rename",
    "sync": "arrow_sync_horizontal_dismiss cloud_sync",
    "screenshot": "screenshot",
    "crop": "crop",
    "brush": "paint_brush paint_brush_vertical",
    "paint": "color color_fill paint_bucket",
    "eraser": "eraser eraser_medium",
    "pen": "pen draw_pen",
    "select": "cursor cursor_click",
    "layers": "layer stack",
    "shapes": "shapes",
    "line": "line line_style",
    "align left": "text_align_left",
    "align right": "text_align_right",
    "align center": "text_align_center",
    "justify": "text_align_justify",
    "bullets": "text_bullet_list text_bullet_list_ltr",
    "numbering": "text_number_list_ltr",
    "increase indent": "text_indent_increase text_indent_increase_ltr",
    "decrease indent": "text_indent_decrease text_indent_decrease_ltr",
    "strikethrough": "text_strikethrough",
    "highlight": "highlight highlight_accent",
    "font size": "text_font_size",
    "text box": "textbox text_t",
    "clear formatting": "text_clear_formatting",
    "line spacing": "text_line_spacing",
    "spelling": "text_proofing_tools text_grammar_checkmark",
    "styles": "text_edit_style text_effects",
    "paragraph": "text_paragraph",
    "superscript": "text_superscript",
    "subscript": "text_subscript",
    "table": "table table_simple",
    "chart": "data_bar_vertical data_pie data_line",
    "equation": "pi",
    "symbol": "omega symbols",
    "book": "book book_open library",
    "list": "list task_list_ltr",
    "grid": "grid grid_dots apps_list_detail",
    "board": "board",
    "code": "code braces",
    "terminal": "window_console prompt",
    "archive folder": "folder_zip",
    "database": "database",
    "key": "key",
    "keyboard": "keyboard",
    "bluetooth": "bluetooth",
    "usb": "usb",
    "battery": "battery_0 battery_5 battery_10 battery_charge",
    "desktop": "desktop laptop",
    "mobile": "phone_mobile tablet",
    "moon": "weather_moon",
    "sun": "weather_sunny",
    "lightbulb": "lightbulb",
    "warning": "warning error_circle",
    "forbidden": "prohibited",
    "recycle": "recycle",
    "checked": "checkbox_checked checkmark_square",
    "circle": "circle radio_button",
    "games": "games joystick",
    "tag": "tag",
    "location target": "target my_location",
    "tab": "tab tab_desktop",
    "task view": "tab_desktop_multiple window_multiple",
    "start": "",
    "edge": "",
    "chrome": "",
    "word": "",
    "outlook": "",
    "copilot": "",
}
NAMES = ("other", *SHAPES)
assert list(NAMES[: len(LABELS)]) == LABELS
INDEX = {name: i for i, name in enumerate(NAMES)}

# Exact, whitelisted UI labels for the optional OS-Atlas training set.
UI_NAMES = {
    **{k: k for k in NAMES[1:]},
    **EXTRA,
    "new tab": "new",
    "sign in": "profile",
    "notifications": "notification",
    "more actions": "more",
    "comments": "comment",
    "show comments": "comment",
    "insert table": "table",
    "text highlight color": "highlight",
    "center": "align center",
    "line up": "up",
    "line down": "down",
    "row up": "up",
    "row down": "down",
    "column left": "back",
    "column right": "forward",
    "close tab": "close",
    "close window": "close",
    "close split screen": "close",
    "previous page": "back",
    "next page": "forward",
    "open settings": "settings",
    "open copilot": "copilot",
    "pictures": "image",
    "images": "image",
    "videos": "video",
    "translate": "language",
    "maps": "map",
    "view site information": "info",
    "google chrome": "chrome",
    "microsoft edge": "edge",
    "recycle bin": "delete",
    "notification chevron": "up",
    "customize quick access toolbar": "down",
    "mute tab": "mute",
    "unmute": "volume",
    "dictate": "microphone",
}

# Shape names, standard control synonyms, and translations. They supply weak
# lexical evidence; none imply the presence or the position of a control.
_NICKNAMES = """
close|dismiss|cross|times|x|cross mark|крестик|закрой|закрытия
minimize|minimise|minus|minus sign|dash|hide window|сверни|минус|свернуть окно
maximize|maximise|square|expand window|разверни|квадрат|развернуть окно
fullscreen|enter fullscreen|full screen mode|развернуть на весь экран
restore|restore size|restore original size|восстановить размер
exit fullscreen|exit full screen|leave full screen|выйти из полноэкранного режима
back|previous page|go back|backwards|left arrow|arrow left|стрелка влево|предыдущая
forward|next page|go forward|right arrow|arrow right|стрелка вправо|следующая
reload|refresh page|refresh|reload page|обнови страницу|перезагрузить
search|magnifying glass|magnifier|loupe|find|лупа|лупу|найди
home|homepage|home page|house|домик|домой
more|dots|three dots|3 dots|kebab|ellipsis|additional options|more tools|троеточие|три точки
menu|hamburger|three lines|3 lines|hamburger menu|navigation|main menu|меню|три полоски
settings|cog|gear|gear wheel|preferences|configuration|настройку|шестеренка|шестеренку
new|plus|plus sign|plus symbol|add|плюс|плюсик
new tab|новая вкладка|новую вкладку
new file|новый файл|new document
favorites|favorite|favourites|favourite|bookmark|bookmarks|star|звезда|звезду|закладки|избранное
folder|explorer|проводник|каталог
save|save as|floppy disk|diskette|дискета|сохрани

delete|bin|trash|trash can|trashcan|waste bin|wastebasket|корзину|корзина
profile|user|account|avatar|my account|person|пользователь|аватар|учетная запись
volume|unmute|sound|audio|speaker|volume down|volume up|динамик|звук
mute|silence|no sound|turn off sound|отключить звук
microphone|mic|диктовка|микрофон
mail|inbox|email|e mail|envelope|почта|конверт
chat|message|conversation|чат|сообщение
up|up arrow|arrow up|вверх|стрелка вверх
down|down arrow|arrow down|dropdown|drop down|вниз|стрелка вниз|выпадающий список
zoom in|magnify|enlarge|приближение
zoom out|отдаление
history|clock|часы
help|question mark|помощь|справка
info|information|about|сведения|информация
keyboard|клавиатура
task view|view tasks|переключить окна
start|start menu|windows|windows logo|меню пуск
network|wifi|wi fi|wireless|internet|сеть
shop|shopping cart|cart|bag|store|магазин|тележка
notification|bell|alerts|notification center|колокольчик|оповещения
lock|padlock|замок
attach|attachment|paperclip|скрепка|прикрепить
check|checkmark|tick|confirm|галочка|подтвердить
checked|checkbox|флажок
extensions|extension|puzzle|plug ins|plugins|расширения
play|start playback|проиграть
stop|стоп|остановить
heart|сердце|сердечко
image|picture|photo|photos|картинки|изображение|фото
camera|фотокамера|камера
video|movie|film|видео
calendar|календарь
download|downloading|загрузка
upload|upload file|загрузить файл
bold|жирный|полужирный
italic|курсив
underline|подчеркивание
cut|scissors|ножницы|вырезать
copy|duplicate|дублировать
undo|отмена действия
redo|повтор действия
text color|цвет текста
pin|закрепить|булавка
tools|wrench|инструменты
language|translation|язык|перевод
globe|planet|world|глобус
apps|applications|приложения
warning|alert|предупреждение
edge|браузер edge
chrome|хром
"""
SYNONYMS = {
    **{k: v for k, v in ALIASES.items() if v in INDEX},
    **UI_NAMES,
}
for _line in _NICKNAMES.strip().splitlines():
    _target, *_forms = _line.split("|")
    if _target in INDEX:
        SYNONYMS.update(dict.fromkeys(_forms, _target))
SYNONYMS.update({name: name for name in NAMES[1:]})
