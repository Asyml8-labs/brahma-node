// SPDX-License-Identifier: AGPL-3.0-only
//! ECDSA P-521 with SHA-512 (JWS ES512), verify only. ring has no P-521, and a verifier works
//! on public values only, so plain big-integer arithmetic in Jacobian coordinates is enough.

use num_bigint::BigUint;
use sha2::{Digest, Sha512};
use std::sync::OnceLock;

struct Curve {
    p: BigUint,
    n: BigUint,
    b: BigUint,
    g: (BigUint, BigUint),
}

fn curve() -> &'static Curve {
    static C: OnceLock<Curve> = OnceLock::new();
    C.get_or_init(|| {
        let h = |s: &str| BigUint::parse_bytes(s.as_bytes(), 16).expect("constant");
        Curve {
            p: (BigUint::from(1u8) << 521) - 1u8,
            n: h(
                "01ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff\
                  fa51868783bf2f966b7fcc0148f709a5d03bb5c9b8899c47aebb6fb71e91386409",
            ),
            b: h(
                "0051953eb9618e1c9a1f929a21a0b68540eea2da725b99b315f3b8b489918ef109\
                  e156193951ec7e937b1652c0bd3bb1bf073573df883d2c34f1ef451fd46b503f00",
            ),
            g: (
                h(
                    "00c6858e06b70404e9cd9e3ecb662395b4429c648139053fb521f828af606b4d3d\
                   baa14b5e77efe75928fe1dc127a2ffa8de3348b3c1856a429bf97e7e31c2e5bd66",
                ),
                h(
                    "011839296a789a3bc0045c8a5fb42c7d1bd998f54449579b446817afbd17273e66\
                   2c97ee72995ef42640c550b9013fad0761353c7086a272c24088be94769fd16650",
                ),
            ),
        }
    })
}

/// A point in Jacobian coordinates; z = 0 is the point at infinity.
#[derive(Clone)]
struct J {
    x: BigUint,
    y: BigUint,
    z: BigUint,
}

fn sub(a: &BigUint, b: &BigUint, p: &BigUint) -> BigUint {
    (a + p - (b % p)) % p
}

fn double(q: &J, p: &BigUint) -> J {
    if q.z == BigUint::ZERO || q.y == BigUint::ZERO {
        return J {
            x: 1u8.into(),
            y: 1u8.into(),
            z: BigUint::ZERO,
        };
    }
    let delta = &q.z * &q.z % p;
    let gamma = &q.y * &q.y % p;
    let beta = &q.x * &gamma % p;
    let alpha = 3u8 * sub(&q.x, &delta, p) * ((&q.x + &delta) % p) % p;
    let x3 = sub(&(&alpha * &alpha % p), &(8u8 * &beta % p), p);
    let yz = (&q.y + &q.z) % p;
    let z3 = sub(&sub(&(&yz * &yz % p), &gamma, p), &delta, p);
    let y3 = sub(
        &(&alpha * sub(&(4u8 * &beta % p), &x3, p) % p),
        &(8u8 * &gamma * &gamma % p),
        p,
    );
    J {
        x: x3,
        y: y3,
        z: z3,
    }
}

fn add(a: &J, b: &J, p: &BigUint) -> J {
    if a.z == BigUint::ZERO {
        return b.clone();
    }
    if b.z == BigUint::ZERO {
        return a.clone();
    }
    let (z1z1, z2z2) = (&a.z * &a.z % p, &b.z * &b.z % p);
    let u1 = &a.x * &z2z2 % p;
    let u2 = &b.x * &z1z1 % p;
    let s1 = &a.y * &b.z % p * &z2z2 % p;
    let s2 = &b.y * &a.z % p * &z1z1 % p;
    if u1 == u2 {
        return if s1 == s2 {
            double(a, p)
        } else {
            J {
                x: 1u8.into(),
                y: 1u8.into(),
                z: BigUint::ZERO,
            }
        };
    }
    let h = sub(&u2, &u1, p);
    let r = sub(&s2, &s1, p);
    let hh = &h * &h % p;
    let hhh = &hh * &h % p;
    let v = &u1 * &hh % p;
    let x3 = sub(&sub(&(&r * &r % p), &hhh, p), &(2u8 * &v % p), p);
    let y3 = sub(&(&r * sub(&v, &x3, p) % p), &(&s1 * &hhh % p), p);
    let z3 = &h * &a.z % p * &b.z % p;
    J {
        x: x3,
        y: y3,
        z: z3,
    }
}

/// u1*G + u2*Q, one shared doubling chain.
fn twin(u1: &BigUint, g: &J, u2: &BigUint, q: &J, p: &BigUint) -> J {
    let gq = add(g, q, p);
    let mut acc = J {
        x: 1u8.into(),
        y: 1u8.into(),
        z: BigUint::ZERO,
    };
    for i in (0..u1.bits().max(u2.bits())).rev() {
        acc = double(&acc, p);
        acc = match (u1.bit(i), u2.bit(i)) {
            (true, true) => add(&acc, &gq, p),
            (true, false) => add(&acc, g, p),
            (false, true) => add(&acc, q, p),
            (false, false) => acc,
        };
    }
    acc
}

/// (x, y) is a point on P-521 (each coordinate 66 big-endian bytes).
pub fn on_curve(x: &[u8], y: &[u8]) -> bool {
    let c = curve();
    let (x, y) = (BigUint::from_bytes_be(x), BigUint::from_bytes_be(y));
    if x >= c.p || y >= c.p {
        return false;
    }
    let p = &c.p;
    let rhs = (&x * &x % p * &x % p + &c.b + p * 3u8 - 3u8 * &x % p) % p;
    &y * &y % p == rhs
}

/// The 132-byte r||s signature over msg verifies under the key (x, y).
pub fn verify(x: &[u8], y: &[u8], msg: &[u8], sig: &[u8]) -> bool {
    if sig.len() != 132 || !on_curve(x, y) {
        return false;
    }
    let c = curve();
    let (r, s) = (
        BigUint::from_bytes_be(&sig[..66]),
        BigUint::from_bytes_be(&sig[66..]),
    );
    let n = &c.n;
    if r == BigUint::ZERO || s == BigUint::ZERO || &r >= n || &s >= n {
        return false;
    }
    let e = BigUint::from_bytes_be(&Sha512::digest(msg));
    let w = s.modpow(&(n - 2u8), n);
    let (u1, u2) = (&e * &w % n, &r * &w % n);
    let one = BigUint::from(1u8);
    let g = J {
        x: c.g.0.clone(),
        y: c.g.1.clone(),
        z: one.clone(),
    };
    let q = J {
        x: BigUint::from_bytes_be(x),
        y: BigUint::from_bytes_be(y),
        z: one,
    };
    let p = &c.p;
    let pt = twin(&u1, &g, &u2, &q, p);
    if pt.z == BigUint::ZERO {
        return false;
    }
    let zz = &pt.z * &pt.z % p;
    let ax = &pt.x * zz.modpow(&(p - 2u8), p) % p;
    ax % n == r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_base_point_is_on_the_curve() {
        let c = curve();
        let b = |v: &BigUint| {
            let mut out = vec![0u8; 66];
            let raw = v.to_bytes_be();
            out[66 - raw.len()..].copy_from_slice(&raw);
            out
        };
        assert!(on_curve(&b(&c.g.0), &b(&c.g.1)));
        assert!(!on_curve(&b(&c.g.0), &b(&(&c.g.1 + 1u8))));
        // n is the base point's order: n*G is the point at infinity, (n-1)*G is not.
        let p = &c.p;
        let g = J {
            x: c.g.0.clone(),
            y: c.g.1.clone(),
            z: 1u8.into(),
        };
        let inf = J {
            x: 1u8.into(),
            y: 1u8.into(),
            z: BigUint::ZERO,
        };
        assert_eq!(twin(&c.n, &g, &BigUint::ZERO, &inf, p).z, BigUint::ZERO);
        assert!(twin(&(&c.n - 1u8), &g, &BigUint::ZERO, &inf, p).z != BigUint::ZERO);
    }
}
#[cfg(test)]
mod dbg {
    use super::*;
    #[test]
    fn dbg_mults() {
        let c = curve();
        let p = &c.p;
        let g = J {
            x: c.g.0.clone(),
            y: c.g.1.clone(),
            z: 1u8.into(),
        };
        let aff = |q: &J| {
            let zz = &q.z * &q.z % p;
            format!("{:x}", &q.x * zz.modpow(&(p - 2u8), p) % p)
        };
        let inf = J {
            x: 1u8.into(),
            y: 1u8.into(),
            z: BigUint::ZERO,
        };
        for k in [2u8, 3, 5] {
            let r = twin(&BigUint::from(k), &g, &BigUint::ZERO, &inf, p);
            println!("{k} {}", &aff(&r)[..18]);
        }
        let d2 = double(&g, p);
        println!("d {}", &aff(&d2)[..18]);
        let a3 = add(&d2, &g, p);
        println!("a {}", &aff(&a3)[..18]);
        let t = twin(&BigUint::from(5u8), &g, &BigUint::from(7u8), &a3, p);
        let u = twin(&BigUint::from(26u8), &g, &BigUint::ZERO, &inf, p);
        println!("t {} {}", &aff(&t)[..18], &aff(&u)[..18]);
        let big = BigUint::parse_bytes(b"1fffffffffffffffffffffffffffffffffffff", 16).unwrap();
        let t = twin(&big, &g, &big, &a3, p);
        let u = twin(&(&big * 4u8), &g, &BigUint::ZERO, &inf, p);
        println!("T {} {}", &aff(&t)[..18], &aff(&u)[..18]);
    }
}
