/// Stochastic sampling from a vector of `f16` logits.
///
/// Supports temperature, top-k and top-p; `temperature == 0.0` selects the
/// greedy argmax.
pub struct Sampler {
    state: u64,
    temperature: f32,
    top_p: f32,
    top_k: usize,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, top_k: usize) -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);

        Self {
            state: seed | 1,
            temperature,
            top_p,
            top_k,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    pub fn sample(&mut self, logits: &[f16]) -> u32 {
        let n = logits.len();
        if n == 0 {
            return 0;
        }

        if self.temperature <= 0.0 {
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                let v = v as f32;
                if v > best_v {
                    best_v = v;
                    best = i;
                }
            }
            return best as u32;
        }

        let inv_temp = 1.0 / self.temperature;
        let mut idx: Vec<usize> = (0..n).collect();
        let mut w: Vec<f32> = logits.iter().map(|&v| v as f32 * inv_temp).collect();

        if self.top_k > 0 && self.top_k < n {
            idx.sort_unstable_by(|&a, &b| w[b].partial_cmp(&w[a]).unwrap());
            idx.truncate(self.top_k);
        }

        let max = idx.iter().map(|&i| w[i]).fold(f32::NEG_INFINITY, f32::max);

        let mut total = 0.0f32;
        for &i in &idx {
            w[i] = (w[i] - max).exp();
            total += w[i];
        }

        if self.top_p < 1.0 {
            idx.sort_unstable_by(|&a, &b| w[b].partial_cmp(&w[a]).unwrap());
            let mut cum = 0.0f32;
            let mut keep = idx.len();
            for (k, &i) in idx.iter().enumerate() {
                cum += w[i];
                if cum > self.top_p * total {
                    keep = k + 1;
                    break;
                }
            }
            idx.truncate(keep);
        }

        let total_w: f64 = idx.iter().map(|&i| w[i] as f64).sum();
        let threshold = (self.next_u64() as f64 / u64::MAX as f64) * total_w;

        let mut acc = 0.0f64;
        for &i in &idx {
            acc += w[i] as f64;
            if acc >= threshold {
                return i as u32;
            }
        }

        *idx.last().unwrap_or(&0) as u32
    }
}
