'use strict';
// Drawing maths shared by the station's Annotate screen and the Annotation Studio.
// It has no page access, so the tests run it in Node.
//
// A view is {scale, x, y}: a point of the image appears at point * scale + offset.
// Boxes and polygons are stored as fractions of the image. Points are image pixels.
const AnnotationShapes = (function(){
  const MIN_SCALE = 0.05, MAX_SCALE = 12;
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

  // View ----------------------------------------------------------------------
  const toImage = (view, x, y) => ({x:(x - view.x) / view.scale, y:(y - view.y) / view.scale});
  function fit(stageWidth, stageHeight, width, height){
    const scale = Math.min(stageWidth / width, stageHeight / height) || 1;
    return {scale:scale, x:(stageWidth - width * scale) / 2, y:(stageHeight - height * scale) / 2};
  }
  // Keeps the image point under (x, y) where it is.
  function zoomAt(view, factor, x, y){
    const point = toImage(view, x, y), scale = clamp(view.scale * factor, MIN_SCALE, MAX_SCALE);
    return {scale:scale, x:x - point.x * scale, y:y - point.y * scale};
  }
  function zoomToBox(box, stageWidth, stageHeight, width, height, pad){
    const scale = clamp(Math.min(stageWidth / Math.max(8, box.bbox_width * width + pad * 2),
      stageHeight / Math.max(8, box.bbox_height * height + pad * 2)), MIN_SCALE, MAX_SCALE);
    return {scale:scale, x:stageWidth / 2 - box.bbox_cx * width * scale, y:stageHeight / 2 - box.bbox_cy * height * scale};
  }

  // Boxes ---------------------------------------------------------------------
  function boxFrom(x1, y1, x2, y2, width, height){
    const left = Math.min(x1, x2), right = Math.max(x1, x2), top = Math.min(y1, y2), bottom = Math.max(y1, y2);
    return {bbox_cx:(left + right) / 2 / width, bbox_cy:(top + bottom) / 2 / height,
      bbox_width:(right - left) / width, bbox_height:(bottom - top) / height};
  }
  function corners(box, width, height){
    return {left:(box.bbox_cx - box.bbox_width / 2) * width, top:(box.bbox_cy - box.bbox_height / 2) * height,
      right:(box.bbox_cx + box.bbox_width / 2) * width, bottom:(box.bbox_cy + box.bbox_height / 2) * height};
  }
  function inBox(box, point, width, height, pad){
    const c = corners(box, width, height);
    return point.x >= c.left - pad && point.x <= c.right + pad && point.y >= c.top - pad && point.y <= c.bottom + pad;
  }

  // Polygons --------------------------------------------------------------------
  function polygonOf(row){
    if(!row || !row.polygon_json) return null;
    let points = row.polygon_json;
    if(typeof points === 'string'){
      try{ points = JSON.parse(points); }catch(error){ return null; }
    }
    return Array.isArray(points) && points.length >= 3 ? points : null;
  }
  function polygonBox(points){
    const xs = points.map(point => point[0]), ys = points.map(point => point[1]);
    return boxFrom(Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys), 1, 1);
  }
  function inPolygon(points, x, y){
    let inside = false;
    for(let i = 0, j = points.length - 1; i < points.length; j = i++){
      const [xi, yi] = points[i], [xj, yj] = points[j];
      if((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }
  function area(points){
    return Math.abs(points.reduce((sum, [x, y], i) => {
      const [nx, ny] = points[(i + 1) % points.length];
      return sum + x * ny - nx * y;
    }, 0)) / 2;
  }
  // The closest edge to (x, y): {index, x, y, distance}. A new point goes after `index`.
  function nearestEdge(points, x, y, width, height){
    let best = null;
    points.forEach(([ax, ay], index) => {
      const [bx, by] = points[(index + 1) % points.length];
      const dx = (bx - ax) * width, dy = (by - ay) * height, length = dx * dx + dy * dy;
      const t = length ? clamp(((x - ax) * width * dx + (y - ay) * height * dy) / length, 0, 1) : 0;
      const px = ax + (bx - ax) * t, py = ay + (by - ay) * t;
      const distance = Math.hypot((x - px) * width, (y - py) * height);
      if(!best || distance < best.distance) best = {index:index, x:px, y:py, distance:distance};
    });
    return best;
  }

  // Shapes ----------------------------------------------------------------------
  // A shape is what one annotation looks like: {class_name, box, polygon, mask}.
  // box is always set. polygon is null for a box. mask is true for a stored mask without a polygon.
  function shapeOf(row){
    const polygon = polygonOf(row);
    return {class_name:row.class_name, polygon:polygon, mask:!polygon && !!row.mask_relative_path,
      box:{bbox_cx:row.bbox_cx, bbox_cy:row.bbox_cy, bbox_width:row.bbox_width, bbox_height:row.bbox_height}};
  }
  // The box of a polygon follows from its points, so it does not count as a difference.
  const outlineOf = shape => shape.polygon || (shape.mask ? 'mask' : shape.box);
  const sameOutline = (a, b) => a === b || JSON.stringify(outlineOf(a)) === JSON.stringify(outlineOf(b));
  const sameShape = (a, b) => a.class_name === b.class_name && sameOutline(a, b);

  // Moves a shape by a fraction of the image and stops at the edge.
  function move(shape, dx, dy){
    const c = corners(shape.box, 1, 1);
    dx = clamp(dx, Math.min(0, -c.left), Math.max(0, 1 - c.right));
    dy = clamp(dy, Math.min(0, -c.top), Math.max(0, 1 - c.bottom));
    if(shape.polygon) return withPolygon(shape, shape.polygon.map(([x, y]) => [clamp(x + dx, 0, 1), clamp(y + dy, 0, 1)]));
    return {...shape, box:{...shape.box, bbox_cx:shape.box.bbox_cx + dx, bbox_cy:shape.box.bbox_cy + dy}};
  }
  const withPolygon = (shape, points) => ({...shape, polygon:points, mask:false, box:polygonBox(points)});

  // Drags one side or corner of a box: handle is any of n, s, e, w, ne, nw, se, sw.
  function resize(shape, handle, x, y, minWidth, minHeight){
    const c = corners(shape.box, 1, 1);
    x = clamp(x, 0, 1); y = clamp(y, 0, 1);
    if(handle.includes('w')) c.left = Math.min(x, c.right - minWidth);
    if(handle.includes('e')) c.right = Math.max(x, c.left + minWidth);
    if(handle.includes('n')) c.top = Math.min(y, c.bottom - minHeight);
    if(handle.includes('s')) c.bottom = Math.max(y, c.top + minHeight);
    return {...shape, box:boxFrom(clamp(c.left, 0, 1), clamp(c.top, 0, 1), clamp(c.right, 0, 1), clamp(c.bottom, 0, 1), 1, 1)};
  }

  // Undo history of one image. A step holds each changed annotation before and after; null means it does not exist.
  class History {
    constructor(limit){ this.limit = limit || 200; this.clear(); }
    clear(){ this.past = []; this.future = []; }
    add(step){
      this.past.push(step); this.future = [];
      if(this.past.length > this.limit) this.past.shift();
    }
    undo(shapes){ return this.apply(shapes, this.past, this.future, 'before'); }
    redo(shapes){ return this.apply(shapes, this.future, this.past, 'after'); }
    apply(shapes, from, to, side){
      const step = from.pop();
      if(!step) return null;
      to.push(step);
      step.forEach(change => { if(change[side]) shapes.set(change.id, change[side]); else shapes.delete(change.id); });
      return step.map(change => change.id);
    }
  }

  // The changes that turn what the server has into what is on screen.
  // saved: Map of id -> {shape, revision}. shapes: Map of id -> shape.
  function changes(saved, shapes){
    const list = [];
    shapes.forEach((shape, id) => {
      const old = saved.get(id);
      if(old && sameShape(old.shape, shape)) return;
      const change = {action:'save', annotation_id:id, revision:old ? old.revision : null, class_name:shape.class_name};
      if(!old || !sameOutline(old.shape, shape)){
        if(shape.polygon) change.polygon = shape.polygon; else if(shape.mask) change.mask = true; else change.box = shape.box;
      }
      list.push(change);
    });
    saved.forEach((old, id) => { if(!shapes.has(id)) list.push({action:'delete', annotation_id:id, revision:old.revision}); });
    return list;
  }

  // Takes in the server's answer and returns the new `saved`. `sent` is a copy of `shapes` from when the request left.
  // Edits made since then stay. Work that someone else added, changed, or deleted meanwhile is shown.
  function merge(saved, shapes, sent, rows){
    const next = new Map(rows.map(row => [row.annotation_id, {shape:shapeOf(row), revision:row.revision, row:row}]));
    next.forEach((item, id) => {
      const local = shapes.get(id);
      if(local ? local === sent.get(id) : !saved.has(id) && !sent.has(id)) shapes.set(id, item.shape);
    });
    [...shapes].forEach(([id, shape]) => { if(!next.has(id) && saved.has(id) && sent.get(id) === shape) shapes.delete(id); });
    return next;
  }

  return {clamp, toImage, fit, zoomAt, zoomToBox, boxFrom, corners, inBox, polygonOf, polygonBox, inPolygon, area, nearestEdge,
    shapeOf, sameShape, move, withPolygon, resize, History, changes, merge};
})();
if(typeof module !== 'undefined') module.exports = AnnotationShapes;
