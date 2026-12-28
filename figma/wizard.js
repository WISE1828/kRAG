const steps = [
  ["Основная информация", "Задайте назначение пространства.", [
    "Режим|Расширенный", "Название|Python Docs", "Описание|Справочник разработчика",
    "Профиль|Универсальный", "Системный промпт|Отвечай по документам и указывай источники."
  ]],
  ["Языковая модель", "Выберите установленную модель.", [
    "Ollama|127.0.0.1:11434", "Модель|qwen3:8b", "Контекст / ответ|8192 / 2048 токенов",
    "Temperature / Top-P|0,3 / 0,9", "Top-K генерации / штраф за повторы|40 / 1,1", "Потоковый ответ|Включён"
  ]],
  ["Векторизация", "Документы и вопросы кодирует одна модель.", [
    "Sentence Transformers|BAAI/bge-m3", "Размерность|1024", "Устройство / пакет|Авто / 32",
    "Нормализация|Включена", "Хранилище|Qdrant Local · Cosine", "Коллекция|ws_8f12a_v1"
  ]],
  ["Обработка документов", "Перекрытие сохраняет связь между фрагментами.", [
    "Стратегия|Recursive · токены", "Размер фрагмента|512", "Перекрытие|64",
    "Разделители|Абзац, строка, предложение, пробел", "Фрагмент 1|…список хранит элементы по порядку.",
    "Фрагмент 2|по порядку. Индексация начинается с нуля."
  ]],
  ["Поиск и контекст", "Из десяти найденных фрагментов в ответ попадут до пяти.", [
    "Стратегия|Dense", "Top-K поиска|10", "Итоговый Top-N|5", "Бюджет контекста|Авто",
    "Источники|Показывать", "Ответы|Только по базе знаний"
  ]],
  ["Источники данных", "Можно продолжить без документов.", [
    "Добавить PDF|Перетащите файл или выберите на диске",
    "Python.pdf|PDF · 2,4 МБ · Готов к загрузке       Удалить", "Индексация|После создания"
  ]],
  ["Подтверждение", "Проверьте параметры перед созданием.", [
    "Пространство|Python Docs · Универсальный", "Модель|Ollama · qwen3:8b",
    "Индекс|BAAI/bge-m3 · Qdrant Local · Cosine",
    "Фрагменты|Recursive · 512 / 64 токена", "Поиск|Dense · 10 → 5", "Документы|1 PDF · 2,4 МБ"
  ]]
];

const font = style => ({ family: "Inter", style });
const fill = value => [{ type: "SOLID", color: { r: value, g: value, b: value } }];

function box(parent, name, x, y, w, h, color, radius = 0) {
  const node = figma.createFrame();
  parent.appendChild(node);
  node.name = name;
  node.resize(w, h);
  Object.assign(node, { x, y, fills: fill(color), cornerRadius: radius });
  return node;
}

function label(parent, text, x, y, size = 18, tone = 0.96, width) {
  const node = figma.createText();
  parent.appendChild(node);
  node.fontName = font(size > 24 ? "Medium" : "Regular");
  node.fontSize = size;
  node.characters = text;
  node.fills = fill(tone);
  if (width) {
    node.textAutoResize = "HEIGHT";
    node.resize(width, node.height);
  }
  node.x = x;
  node.y = y;
  return node;
}

function button(parent, caption, x, y, w) {
  const b = box(parent, caption, x, y, w, 46, 0.96, 23);
  const title = label(b, caption, 0, 12, 17, 0.05);
  title.x = (w - title.width) / 2;
}

async function build() {
  await Promise.all(["Regular", "Medium"].map(s => figma.loadFontAsync(font(s))));
  const page = figma.createPage();
  page.name = "kRAG · Создание пространства";
  await figma.setCurrentPageAsync(page);
  const frames = steps.map(([name, hint, rows], i) => {
    const screen = box(page, (i + 1) + " · " + name, i * 2020, 0, 1920, 1080, 0.05);
    button(screen, "Пространства", 688, 56, 168);
    label(screen, "Базы знаний", 890, 68);
    label(screen, "Модели", 1060, 68);
    const card = box(screen, name, 344, 186, 1232, 778, 0.074, 32);
    label(card, "Создать пространство    /    " + (i + 1) + " из 7", 64, 68, 17, 0.69);
    label(card, name, 64, 122, 34, 1, 485);
    label(card, hint, 64, 190, 21, 0.68, 430);
    label(card, "Локально", 64, 292, 17, 0.8);
    rows.forEach((row, j) => {
      const [key, value] = row.split("|");
      const y = 55 + j * 99;
      label(card, key, 626, y, 16, 0.72);
      const field = box(card, key, 608, y + 28, 560, 48, 0.074, 24);
      field.strokes = fill(0.52);
      label(field, value, 20, 13, 17);
    });
    if (i) label(card, "Назад", 64, 691);
    if (i === 6) label(card, "Сохранить черновик", 682, 691);
    button(card, i === 6 ? "Создать пространство" : "Далее", i === 6 ? 916 : 1056, 678, i === 6 ? 252 : 112);
    return screen;
  });
  figma.viewport.scrollAndZoomIntoView([frames[0]]);
  figma.closePlugin();
}
build().catch(error => figma.closePlugin(String(error)));
