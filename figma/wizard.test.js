const assert = require("node:assert/strict");
const test = require("node:test");
const manifest = require("./manifest.json");

test("wizard creates seven screens on a separate page", async () => {
  function frame() {
    return {
      children: [],
      appendChild(child) { this.children.push(child); },
      resize(width, height) { Object.assign(this, {width, height}); }
    };
  }
  const page = frame();
  await new Promise((resolve, reject) => {
    global.figma = {
      createPage: () => page, createFrame: frame, createText: frame,
      loadFontAsync: async () => {}, setCurrentPageAsync: async p => assert.equal(p, page),
      viewport: {scrollAndZoomIntoView() {}},
      closePlugin: error => error ? reject(Error(error)) : resolve()
    };
    require("./" + manifest.main);
  });
  assert.equal(page.children.length, 7);
  assert.match(page.children[0].name, /Основная информация/);
  assert.match(page.children[6].name, /Подтверждение/);
  for (const screen of page.children) {
    const card = screen.children.at(-1);
    for (const child of card.children.filter(c => c.height)) {
      assert.ok(child.y + child.height <= card.height);
      assert.ok(child.x + child.width <= card.width);
    }
  }
});
