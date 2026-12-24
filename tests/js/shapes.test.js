'use strict';
const test = require('node:test'), assert = require('node:assert');
const S = require('../../static/platform/shapes.js');
const box = (cx, cy, w, h) => ({bbox_cx:cx, bbox_cy:cy, bbox_width:w, bbox_height:h});
const shape = extra => ({class_name:'present', polygon:null, mask:false, box:box(.5, .5, .2, .2), ...extra});
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, a + ' is not ' + b);
const row = (id, revision, cx) => ({annotation_id:id, revision:revision, class_name:'present', polygon_json:null, mask_relative_path:null, ...box(cx, .5, .2, .2)});

test('zooming keeps the point under the pointer in place', () => {
  const view = S.fit(800, 600, 2448, 2048), before = S.toImage(view, 300, 200), after = S.toImage(S.zoomAt(view, 3, 300, 200), 300, 200);
  near(before.x, after.x); near(before.y, after.y);
  assert.equal(S.zoomAt(view, 1e9, 0, 0).scale, 12);
});
test('moving stops at the edge and keeps the size', () => {
  const moved = S.move(shape(), 5, -5);
  near(moved.box.bbox_cx, .9); near(moved.box.bbox_cy, .1); near(moved.box.bbox_width, .2);
  const polygon = S.move(S.withPolygon(shape(), [[.1, .1], [.3, .1], [.2, .4]]), -1, 0);
  near(polygon.polygon[0][0], 0); near(polygon.polygon[1][0], .2); near(polygon.box.bbox_cx, .1);
});
test('a side cannot be dragged past the other side or off the image', () => {
  const small = S.resize(shape(), 'e', .1, .5, .01, .01);
  near(small.box.bbox_width, .01); near(S.corners(small.box, 1, 1).left, .4);
  const large = S.resize(shape(), 'nw', -3, -3, .01, .01), c = S.corners(large.box, 1, 1);
  near(c.left, 0); near(c.top, 0); near(c.right, .6);
});
test('polygon area, hit test, and nearest edge', () => {
  const square = [[.2, .2], [.6, .2], [.6, .6], [.2, .6]];
  near(S.area(square), .16);
  assert.ok(S.inPolygon(square, .4, .4)); assert.ok(!S.inPolygon(square, .7, .4));
  const edge = S.nearestEdge(square, .4, .19, 100, 100);
  assert.equal(edge.index, 0); near(edge.x, .4); near(edge.distance, 1);
  assert.equal(S.polygonOf({polygon_json:'not json'}), null);
});
test('undo and redo restore exact shapes, and a new edit drops the redo steps', () => {
  const shapes = new Map(), history = new S.History(2), one = shape(), two = S.move(one, .1, 0);
  shapes.set('a', one); history.add([{id:'a', before:null, after:one}]);
  shapes.set('a', two); history.add([{id:'a', before:one, after:two}]);
  history.undo(shapes); assert.equal(shapes.get('a'), one);
  history.undo(shapes); assert.ok(!shapes.has('a'));
  assert.equal(history.undo(shapes), null);
  history.redo(shapes); assert.equal(shapes.get('a'), one);
  history.add([{id:'a', before:one, after:null}]);
  assert.equal(history.redo(shapes), null);
  history.add([]); history.add([]); assert.equal(history.past.length, 2);
});
test('only differences are sent', () => {
  const saved = new Map([['a', {shape:shape(), revision:3}], ['b', {shape:shape(), revision:4}], ['c', {shape:shape(), revision:5}]]);
  const shapes = new Map([['a', shape()], ['b', shape({class_name:'missing'})], ['d', shape()]]);
  assert.deepEqual(S.changes(saved, shapes), [
    {action:'save', annotation_id:'b', revision:4, class_name:'missing'},
    {action:'save', annotation_id:'d', revision:null, class_name:'present', box:box(.5, .5, .2, .2)},
    {action:'delete', annotation_id:'c', revision:5}]);
});
test('an answer keeps newer edits and shows the work of others', () => {
  const start = cx => S.shapeOf(row('x', 1, cx));
  const saved = new Map(['same', 'edited', 'removed', 'theirs', 'gone'].map(id => [id, {shape:start(.5), revision:1}]));
  const shapes = new Map(['same', 'edited', 'theirs', 'gone'].map(id => [id, saved.get(id).shape]));
  shapes.set('mine', start(.2));
  const sent = new Map(shapes);
  const newer = start(.3); shapes.set('edited', newer); shapes.delete('mine'); shapes.set('late', start(.7));  // After the request left.
  const next = S.merge(saved, shapes, sent, [row('same', 1, .5), row('edited', 2, .5), row('removed', 1, .5), row('theirs', 9, .6), row('mine', 2, .2), row('added', 3, .4)]);
  assert.equal(shapes.get('edited'), newer);
  assert.equal(shapes.get('theirs').box.bbox_cx, .6);
  assert.ok(shapes.has('added') && shapes.has('late'));
  assert.ok(!shapes.has('gone') && !shapes.has('mine') && !shapes.has('removed'));
  assert.deepEqual(S.changes(next, shapes).map(item => [item.action, item.annotation_id]).sort(), [['delete', 'mine'], ['delete', 'removed'], ['save', 'edited'], ['save', 'late']]);
});
