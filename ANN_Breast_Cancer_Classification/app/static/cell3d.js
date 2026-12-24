// Cellules 3D en WebGL, sans bibliothèque externe.
const NOISE = `
vec3 mod289(vec3 x){return x-floor(x/289.)*289.;} vec4 mod289(vec4 x){return x-floor(x/289.)*289.;}
vec4 permute(vec4 x){return mod289((x*34.+1.)*x);}
float snoise(vec3 v){
  const vec2 C=vec2(1./6.,1./3.);
  vec3 i=floor(v+dot(v,C.yyy)), x0=v-i+dot(i,C.xxx);
  vec3 g=step(x0.yzx,x0.xyz), l=1.-g, i1=min(g,l.zxy), i2=max(g,l.zxy);
  vec3 x1=x0-i1+C.xxx, x2=x0-i2+C.yyy, x3=x0-.5; i=mod289(i);
  vec4 p=permute(permute(permute(i.z+vec4(0.,i1.z,i2.z,1.))+i.y+vec4(0.,i1.y,i2.y,1.))+i.x+vec4(0.,i1.x,i2.x,1.));
  vec4 j=p-49.*floor(p/49.), x_=floor(j/7.), y_=floor(j-7.*x_);
  vec4 x=x_*(2./7.)+.5/7.-1., y=y_*(2./7.)+.5/7.-1., h=1.-abs(x)-abs(y);
  vec4 b0=vec4(x.xy,y.xy), b1=vec4(x.zw,y.zw), s0=floor(b0)*2.+1., s1=floor(b1)*2.+1., sh=-step(h,vec4(0.));
  vec4 a0=b0.xzyw+s0.xzyw*sh.xxyy, a1=b1.xzyw+s1.xzyw*sh.zzww;
  vec3 p0=vec3(a0.xy,h.x),p1=vec3(a0.zw,h.y),p2=vec3(a1.xy,h.z),p3=vec3(a1.zw,h.w);
  vec4 n=1.79284291-.85373472*vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3));
  p0*=n.x;p1*=n.y;p2*=n.z;p3*=n.w;
  vec4 m=max(.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.); m*=m;
  return 42.*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));
}`;

const VERTEX = `precision highp float;
attribute vec3 p; uniform mat3 R; uniform vec3 O; uniform float S,A,T,lump,rough,stretch,seed;
varying vec3 N,W,L;
${NOISE}
vec3 shape(vec3 q){
  float d=1.+lump*snoise(q*1.5+seed+T*.06)+rough*snoise(q*4.2-seed);
  return q*d*vec3(1.+stretch,1.-stretch*.6,1.);
}
void main(){
  vec3 a=normalize(abs(p.y)<.9?cross(p,vec3(0,1,0)):cross(p,vec3(1,0,0))), b=cross(p,a);
  vec3 c=shape(p), u=shape(normalize(p+a*.02))-c, v=shape(normalize(p+b*.02))-c, n=normalize(cross(u,v));
  if(dot(n,p)<0.) n=-n;
  N=R*n; W=R*c*S+O; L=p;
  float w=6.-W.z;
  gl_Position=vec4(W.x*2.6/A,W.y*2.6,w*1.182-2.182,w);
}`;

const FRAGMENT = `precision highp float;
varying vec3 N,W,L; uniform vec3 light,core,edge,rim; uniform float grain,shell,alpha,seed;
${NOISE}
void main(){
  vec3 n=normalize(N), e=normalize(vec3(0,0,6.)-W), l=normalize(light);
  float f=pow(1.-max(dot(n,e),0.),2.2);
  float spec=pow(max(dot(n,normalize(l+e)),0.),42.);
  if(shell>.5){ float a=(f*.62+spec*.35+.05)*alpha; gl_FragColor=vec4(mix(edge,vec3(1.),spec)*a,a); return; }
  float g=snoise(L*5.+seed)*.6+snoise(L*11.-seed)*.4;
  float diff=max(dot(n,l),0.)*.75+.35;
  vec3 c=mix(core,edge,clamp(.35+g*grain,0.,1.))*diff;
  c+=rim*f*.75+vec3(1.)*spec*.4;
  gl_FragColor=vec4(c*alpha,alpha);
}`;

function icosphere(level) {
  const t = (1 + Math.sqrt(5)) / 2;
  const unit = (v) => { const k = Math.hypot(...v); return v.map((c) => c / k); };
  const points = [[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],[t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]].map(unit);
  let faces = [[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]];
  for (let i = 0; i < level; i++) {
    const seen = new Map(), next = [];
    const mid = (a, b) => {
      const key = a < b ? a * 65536 + b : b * 65536 + a;
      if (!seen.has(key)) seen.set(key, points.push(unit(points[a].map((c, k) => c + points[b][k]))) - 1);
      return seen.get(key);
    };
    for (const [a, b, c] of faces) {
      const x = mid(a, b), y = mid(b, c), z = mid(c, a);
      next.push([a, x, z], [b, y, x], [c, z, y], [x, y, z]);
    }
    faces = next;
  }
  return { vertices: new Float32Array(points.flat()), indices: new Uint16Array(faces.flat()) };
}

export class CellScene {
  constructor(canvas, { detail = 4, maxRatio = 2 } = {}) {
    this.canvas = canvas;
    this.maxRatio = maxRatio;
    const gl = this.gl = canvas.getContext('webgl', { alpha: true, antialias: true, premultipliedAlpha: true });
    if (!gl) throw new Error('WebGL indisponible');
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    gl.useProgram(program);
    const mesh = icosphere(detail);
    this.count = mesh.indices.length;
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
    const position = gl.getAttribLocation(program, 'p');
    gl.enableVertexAttribArray(position);
    gl.vertexAttribPointer(position, 3, gl.FLOAT, false, 0, 0);
    this.u = {};
    for (const n of ['R','O','S','A','T','lump','rough','stretch','seed','light','core','edge','rim','grain','shell','alpha'])
      this.u[n] = gl.getUniformLocation(program, n);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  begin(time, light) {
    const { gl, canvas, u } = this;
    const ratio = Math.min(devicePixelRatio || 1, this.maxRatio);
    const w = Math.max(1, Math.round(canvas.clientWidth * ratio)), h = Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform1f(u.A, w / h);
    gl.uniform1f(u.T, time);
    gl.uniform3fv(u.light, light);
  }

  draw({ rx = 0, ry = 0, offset = [0, 0, 0], scale = 1, lump = 0.08, rough = 0, stretch = 0, seed = 0,
         core, edge, rim = [0, 0, 0], grain = 0.5, shell = false, alpha = 1 }) {
    const { gl, u } = this, cx = Math.cos(rx), sx = Math.sin(rx), cy = Math.cos(ry), sy = Math.sin(ry);
    gl.uniformMatrix3fv(u.R, false, [cy, sx * sy, -cx * sy, 0, cx, sx, sy, -sx * cy, cx * cy]);
    gl.uniform3fv(u.O, offset);
    for (const [k, v] of Object.entries({ S: scale, lump, rough, stretch, seed, grain, alpha })) gl.uniform1f(u[k], v);
    gl.uniform1f(u.shell, shell ? 1 : 0);
    gl.uniform3fv(u.core, core);
    gl.uniform3fv(u.edge, edge);
    gl.uniform3fv(u.rim, rim);
    gl.depthMask(!shell);
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_SHORT, 0);
    gl.depthMask(true);
  }
}
