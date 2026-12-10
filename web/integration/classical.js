// Browser implementation of the C0 piecewise-affine portrait model.
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const interpolate = (a, b, t) => a + (b - a) * t;

export function drawContained(ctx, image) {
  const { width, height } = ctx.canvas;
  const imageWidth = image.naturalWidth || image.width;
  const imageHeight = image.naturalHeight || image.height;
  const scale = Math.min(width / imageWidth, height / imageHeight);
  const w = imageWidth * scale;
  const h = imageHeight * scale;
  const left = (width - w) / 2;
  const top = (height - h) / 2;
  ctx.fillStyle = '#0a0c0d';
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(image, left, top, w, h);
  return { left, top, right: left + w, bottom: top + h };
}

export class ClassicalPortrait {
  constructor(output) {
    this.ctx = output.getContext('2d', { alpha: false });
    this.source = document.createElement('canvas');
    this.source.width = output.width;
    this.source.height = output.height;
    this.sourceCtx = this.source.getContext('2d', { alpha: false });
  }

  setImage(image) {
    this.box = drawContained(this.sourceCtx, image);
    this.mesh = null;
    this.drawnOpening = undefined;
    this.render(0);
  }

  setPoints(points) {
    this.mesh = makeMesh(points, this.box);
    this.drawnOpening = undefined;
  }

  render(opening) {
    const amount = this.mesh && opening >= .012 ? opening : 0;
    if (amount === this.drawnOpening) return;
    paint(this.ctx, this.source, this.mesh, amount);
    this.drawnOpening = amount;
  }
}

function makeMesh([left, right, upper, lower], imageBox) {
  const width = right[0] - left[0];
  const mid = (upper[0] + lower[0]) * .5;
  const minY = Math.min(left[1], right[1], upper[1]);
  const maxY = Math.max(left[1], right[1], lower[1]);
  if (width < 10 || mid <= left[0] + 2 || mid >= right[0] - 2 || lower[1] <= upper[1] + 1) {
    throw new Error('The mouth landmarks are too close together or out of order.');
  }

  const x0 = Math.max(imageBox.left, left[0] - width * .42);
  const x4 = Math.min(imageBox.right, right[0] + width * .42);
  const y0 = Math.max(imageBox.top, minY - width * .44);
  const y3 = Math.min(imageBox.bottom, maxY + width * .64);
  const edge = Math.max(1, width * .015);
  const center = (upper[1] + lower[1]) / 2;
  if (left[0] - x0 < 2 || x4 - right[0] < 2 || minY - y0 <= edge + 1 || y3 - maxY <= edge + 1) {
    throw new Error('The mouth needs some space on all sides.');
  }
  const xs = [x0, left[0], mid, right[0], x4];
  const upperYs = [left[1] - edge, left[1] - edge, upper[1], right[1] - edge, right[1] - edge];
  const lowerYs = [left[1] + edge, left[1] + edge, lower[1], right[1] + edge, right[1] + edge];
  const points = [xs.map(x => [x, y0]), xs.map((x,i) => [x, upperYs[i]]),
    xs.map((x,i) => [x, lowerYs[i]]), xs.map(x => [x, y3])].flat();
  const triangles = [];
  for (let row = 0; row < 3; row++) {
    for (let col = 1; col <= 2; col++) {
      const a = row * 5 + col;
      triangles.push([a, a + 1, a + 5], [a + 1, a + 6, a + 5]);
    }
  }
  return {
    points, triangles, left, right, mid, center, upperY: upper[1], lowerY: lower[1],
    rise: Math.min(width * .055, (upper[1] - y0) * .6),
    fall: Math.min(width * .19, (y3 - lower[1]) * .65),
  };
}

// Each triangle maps three source points to three destination points by an affine transform.
function warpTriangle(ctx, source, src, dst) {
  const [[x0,y0], [x1,y1], [x2,y2]] = src;
  const [[u0,v0], [u1,v1], [u2,v2]] = dst;
  const a = x1 - x0, b = y1 - y0, c = x2 - x0, d = y2 - y0;
  const det = a * d - b * c;
  const A = ((u1 - u0) * d - (u2 - u0) * b) / det;
  const B = ((v1 - v0) * d - (v2 - v0) * b) / det;
  const C = (a * (u2 - u0) - c * (u1 - u0)) / det;
  const D = (a * (v2 - v0) - c * (v1 - v0)) / det;
  const cx = (u0 + u1 + u2) / 3;
  const cy = (v0 + v1 + v2) / 3;
  ctx.save();
  ctx.beginPath();
  for (const [x, y] of dst) {
    const margin = .65 / Math.max(1, Math.hypot(x - cx, y - cy));
    ctx.lineTo(x + (x - cx) * margin, y + (y - cy) * margin);
  }
  ctx.closePath();
  ctx.clip();
  ctx.transform(A, B, C, D, u0 - A * x0 - C * y0, v0 - B * x0 - D * y0);
  ctx.drawImage(source, 0, 0);
  ctx.restore();
}

function paint(ctx, source, mesh, amount) {
  ctx.drawImage(source, 0, 0);
  if (amount === 0) return;
  const { points, triangles, left, right, mid, center, rise, fall, upperY, lowerY } = mesh;
  const target = points.slice();
  target[7] = [mid, upperY - rise * amount];
  target[12] = [mid, lowerY + fall * amount];
  for (const triangle of triangles) {
    warpTriangle(ctx, source, triangle.map(i => points[i]), triangle.map(i => target[i]));
  }
  const centerTop = interpolate(center, upperY, .4) - rise * amount;
  const centerBottom = interpolate(center, lowerY, .36) + fall * amount;
  ctx.save();
  ctx.globalAlpha = clamp(amount * 3.5, 0, .98);
  ctx.fillStyle = '#281719';
  ctx.beginPath();
  ctx.moveTo(...left);
  ctx.quadraticCurveTo(mid, 2 * centerTop - (left[1] + right[1]) / 2, ...right);
  ctx.quadraticCurveTo(mid, 2 * centerBottom - (left[1] + right[1]) / 2, ...left);
  ctx.fill();
  ctx.restore();
}
