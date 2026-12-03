"use strict";

function createForestPredictor(data) {
  let offset = 0;
  const columns = data.categories.map((values) => {
    const indices = new Map(values.map((value, index) => [value, offset + index]));
    offset += values.length;
    return indices;
  });

  return function predict(values) {
    const active = new Set(values.map((value, column) =>
      columns[column].get(value === "?" ? data.missing : value),
    ));
    let scoreP = 0;
    let scoreE = 0;

    for (const tree of data.trees) {
      let node = tree[0];
      while (node.length === 4) {
        const [feature, threshold, left, right] = node;
        const value = Number(active.has(feature));
        node = tree[value <= threshold ? left : right];
      }
      scoreP += node[0];
      scoreE += node[1];
    }

    return {
      label: scoreE > scoreP ? "e" : "p",
      p: scoreP / data.trees.length,
      e: scoreE / data.trees.length,
    };
  };
}
