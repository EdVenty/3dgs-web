(module
(memory (export "memory") 1)
(func (export "depth") (param $n i32)(param $x f32)(param $y f32)(param $z f32)
(local $i i32)
(loop $again
(v128.store (i32.add (local.get $i)(i32.mul (local.get $n)(i32.const 3)))
(f32x4.add
 (f32x4.add
  (f32x4.mul (v128.load (local.get $i))(f32x4.splat (local.get $x)))
  (f32x4.mul (v128.load (i32.add (local.get $i)(local.get $n)))(f32x4.splat (local.get $y))))
 (f32x4.mul (v128.load (i32.add (local.get $i)(i32.mul (local.get $n)(i32.const 2))))(f32x4.splat (local.get $z)))))
(local.set $i (i32.add (local.get $i)(i32.const 16)))
(br_if $again (i32.lt_u (local.get $i)(local.get $n))))))
