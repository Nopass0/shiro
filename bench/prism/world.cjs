'use strict'

// In-memory player movement bodies only. No server, game, credentials, chat,
// inventory, external sockets or calls to the protocol client/server APIs.
const assert = require('node:assert/strict')
const readline = require('node:readline')
const { createHash } = require('node:crypto')
const { createSerializer, createDeserializer } = require('./minecraft-protocol/src/transforms/serializer')
const { Physics, PlayerState } = require('./prismarine-physics')
const { Vec3 } = require('vec3')
const version = '1.21.1'
const mc = require('minecraft-data')(version)
assert.equal(mc.version.version, 767)
const tx = createSerializer({ state: 'play', version })
const rx = createDeserializer({ state: 'play', version, isServer: true })
const keyNames = ['forward', 'back', 'left', 'right', 'jump', 'sprint', 'sneak']
const full = [[0, 0, 0, 1, 1, 1]]
const rad = Math.PI / 180
const floor = 64
let seq, e, api, level, sprint, sneak, frames, edges, checksum, wires
function echo (name, params) {
  // The compact length prefix is omitted. Decode in the reverse role and
  // require the exact expected body length + independent field checks.
  const raw = tx.createPacketBuffer({ name, params })
  const received = rx.parsePacketBuffer(raw)
  assert.equal(received.metadata.size, raw.length)
  const packet = received.data
  assert.equal(packet.name, name)
  if (name === 'position_look') {
    assert.equal(raw.length, 34)
    assert.equal(raw[0], 0x1b)
    for (const [i, k] of ['x', 'y', 'z'].entries()) {
      assert.equal(raw.readDoubleBE(i * 8 + 1), params[k])
      assert.equal(params[k], packet.params[k])
    }
    for (const [i, k] of ['yaw', 'pitch'].entries()) {
      assert.equal(raw.readFloatBE(i * 4 + 25), Math.fround(params[k]))
      assert.equal(packet.params[k], Math.fround(params[k]))
    }
    assert.equal(packet.params.onGround, params.onGround)
    assert.equal(raw[33], Number(params.onGround))
    frames++
  } else {
    assert.equal(name, 'entity_action')
    assert.equal(raw.length, 4)
    assert.equal(raw[0], 0x25)
    assert.equal(raw[1], 1)
    assert.equal(raw[2], {
      start_sprinting: 3, stop_sprinting: 4,
      start_sneaking: 0, stop_sneaking: 1
    }[params.actionId])
    assert.equal(raw[3], 0)
    assert.deepEqual(packet.params, params)
    edges++
  }
  checksum.update(raw)
  wires += raw.length
  return packet.params
}

function syncKeys (pressSprint, pressSneak) {
  for (const [key, before, now] of [
    ['sprinting', sprint, pressSprint], ['sneaking', sneak, pressSneak]
  ]) {
    if (now !== before) {
      const actionId = (now ? 'start_' : 'stop_') + key
      echo('entity_action', { entityId: 1, actionId, jumpBoost: 0 })
    }
  }
  sprint = pressSprint
  sneak = pressSneak
}

function setup ([start, speed, ...gates]) {
  // Corridor +Z maps to the north (-Z). World x=0 runs along block centres.
  const barriers = new Map()
  assert.equal(gates.length, 6)
  for (let i = 0; i < gates.length; i += 2) {
    const x = gates[i]
    const z = gates[i + 1]
    assert(Number.isInteger(x) && Math.abs(x) <= 2 && Number.isInteger(z) && z > 3)
    barriers.set(-z - 1, x)
  }
  assert.equal(barriers.size, 3)
  level = {
    getBlock (loc) {
      const p = loc.floored()
      const rel = p.y - floor
      const post = barriers.get(p.z)
      const gate = post !== undefined && (Math.abs(p.x - post) > 1 || rel === 0 || rel >= 4)
      if (rel >= 0 && (rel >= 5 || (!gate && p.x > -5 && p.x < 5))) return null
      return { type: mc.blocksByName.stone.id, metadata: 0, boundingBox: 'block', shapes: full, position: p }
    }
  }
  api = Physics(mc, level)
  e = new PlayerState({
    version,
    entity: {
      position: new Vec3(start + 0.5, floor, 0), velocity: new Vec3(0, -0.0784, -speed),
      yaw: 0, pitch: 0, onGround: true, effects: {}, elytraFlying: false
    },
    jumpTicks: 0, jumpQueued: false, fireworkRocketDuration: 0, inventory: { slots: [] }
  }, {})
  seq = edges = frames = wires = 0
  sprint = sneak = false
  checksum = createHash('sha256')
  return 'ready'
}

function advance ([tick, mask, yaw, pitch]) {
  assert(e && tick === ++seq && seq <= 160)
  assert(Number.isSafeInteger(mask) && mask >= 0 && mask < 128)
  assert((mask & 3) !== 3 && (mask & 12) !== 12 && (mask & 96) !== 96)
  assert(Number.isFinite(yaw) && Math.abs(pitch) <= 90)
  // Prismarine faces north at zero, positive radians go left and up.
  e.yaw = -yaw * rad
  e.pitch = -pitch * rad
  for (const [i, key] of keyNames.entries()) e.control[key] = !!(mask & (1 << i))
  syncKeys(e.control.sprint, e.control.sneak)
  api.simulatePlayer(e, level)
  const p = echo('position_look', {
    x: e.pos.x, y: e.pos.y, z: e.pos.z, yaw: 180 + yaw, pitch, onGround: e.onGround
  })
  const state = [
    tick, p.x - 0.5, p.y - floor, -p.z, e.vel.x, e.vel.y, -e.vel.z,
    Number(p.onGround), Number(e.isCollidedHorizontally), p.yaw - 180, p.pitch
  ]
  assert(state.every(Number.isFinite))
  return state.join(' ')
}

function finish () {
  assert(e && frames === seq)
  syncKeys(false, false)
  e = null
  return [frames, edges, wires, checksum.digest('hex')].join(' ')
}

function audit () {
  const inputs = [0, 0, 0, 6, -2, 12, 2, 18]
  for (const [yaw, key, expected] of [[0, 1, 1], [90, 1, 1], [-90, 1, -1], [0, 8, 1], [0, 4, -1]]) {
    setup(inputs)
    advance([1, key, yaw, 0])
    assert.equal(Math.sign(key === 1 && yaw === 0 ? -e.pos.z : e.pos.x - 0.5), expected)
    finish()
  }
  for (const jump of [false, true]) {
    setup(inputs)
    for (let i = 1; i <= 38; i++) advance([i, 33 + (jump && i === 18 ? 16 : 0), 0, 0])
    if (jump) assert(-e.pos.z > 7.3)
    else assert(Math.abs(-e.pos.z - 5.7) < 0.0001)
    finish()
  }
  setup(inputs)
  advance([1, 64, 0, -12.5])
  advance([2, 0, 0, 30])
  assert.equal(edges, 2)
  finish()
}

audit()
if (process.argv[2] === '--audit') {
  process.stdout.write('ok\n')
} else {
  const input = readline.createInterface({ input: process.stdin, crlfDelay: Infinity, terminal: false })
  input.on('line', line => {
    const [kind, ...data] = line.split(' ')
    const fields = data.map(Number)
    assert(fields.every(Number.isFinite))
    let result
    if (kind === 'begin' && !e) result = setup(fields)
    else if (kind === 'tick' && fields.length === 4) result = advance(fields)
    else if (kind === 'end' && !fields.length) result = finish()
    else throw new Error('invalid operation')
    process.stdout.write(result + '\n')
  })
  input.on('close', () => assert(!e))
}
