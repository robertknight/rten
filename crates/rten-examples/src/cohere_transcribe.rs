use std::error::Error;
use std::time::{Duration, Instant};

use argh::FromArgs;
use rten::{FloatOperators, Model, NodeId, Value};
use rten_fft::{Direction, Fft};
use rten_generate::{Generator, GeneratorConfig, GeneratorUtils};
use rten_tensor::NdTensor;
use rten_tensor::prelude::*;
use rten_text::Tokenizer;

/// Recognize speech in an audio file using Cohere Transcribe 2.
#[derive(FromArgs)]
struct Args {
    /// audio encoder model
    #[argh(positional)]
    encoder_model: String,

    /// text decoder model
    #[argh(positional)]
    decoder_model: String,

    /// tokenizer.json file
    #[argh(positional)]
    tokenizer_config: String,

    /// path to audio file (16 kHz .wav)
    #[argh(positional)]
    audio_path: String,

    /// language of the speech (eg. "en"). Detected automatically if omitted.
    #[argh(option, short = 'l')]
    language: Option<String>,

    /// produce a "clean" transcript without fillers and repetitions, instead
    /// of a verbatim one
    #[argh(switch)]
    clean: bool,
}

/// Languages supported by the model.
const LANGUAGES: [&str; 14] = [
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// Expected audio sample rate in Hz.
const SAMPLE_RATE: u32 = 16_000;

/// Feature extraction parameters, from the model's `processor_config.json`.
const N_FFT: usize = 512;
const WIN_LENGTH: usize = 400;
const HOP_LENGTH: usize = 160;
const N_MELS: usize = 128;
const PREEMPHASIS: f32 = 0.97;

/// Maximum length of an audio chunk, in seconds.
const MAX_CHUNK_SECS: f32 = 35.;

/// Size of the window at the end of each chunk that is searched for a quiet
/// point to split the audio at, in seconds.
const SPLIT_SEARCH_SECS: f32 = 5.;

/// Maximum number of tokens (including the prompt) per chunk.
const MAX_TOKENS_PER_CHUNK: usize = 512;

/// Read a .wav audio file into a sequence of mono samples with values in
/// [-1, 1].
fn read_wav_file(path: &str) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.sample_rate != SAMPLE_RATE {
        return Err(format!(
            "sample rate is {} Hz, this model expects {} Hz",
            spec.sample_rate, SAMPLE_RATE
        )
        .into());
    }

    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    };

    // Samples from different channels are interleaved. Average them to get
    // mono audio.
    let channels = spec.channels as usize;
    Ok(samples
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect())
}

/// Compute a mel filter bank with Slaney-style mel scale and normalization.
///
/// Returns a `[n_fft / 2 + 1, n_mels]` matrix. This matches
/// `transformers.audio_utils.mel_filter_bank` with `norm="slaney",
/// mel_scale="slaney"`.
fn mel_filter_bank(n_fft: usize, n_mels: usize, sample_rate: u32) -> NdTensor<f32, 2> {
    // The Slaney scale is linear below 1 kHz and logarithmic above.
    let log_step = 6.4f64.ln() / 27.;
    let hz_to_mel = |hz: f64| {
        if hz < 1000. {
            3. * hz / 200.
        } else {
            15. + (hz / 1000.).ln() / log_step
        }
    };
    let mel_to_hz = |mel: f64| {
        if mel < 15. {
            200. * mel / 3.
        } else {
            1000. * (log_step * (mel - 15.)).exp()
        }
    };

    let n_freqs = n_fft / 2 + 1;
    let max_freq = sample_rate as f64 / 2.;
    let max_mel = hz_to_mel(max_freq);

    // Center frequencies of the triangular filters, plus their outer edges.
    let filter_freqs: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(max_mel * i as f64 / (n_mels + 1) as f64))
        .collect();

    NdTensor::from_fn([n_freqs, n_mels], |[freq_idx, mel]| {
        let freq = max_freq * freq_idx as f64 / (n_freqs - 1) as f64;
        let [lower, center, upper] = [mel, mel + 1, mel + 2].map(|i| filter_freqs[i]);
        let rising = (freq - lower) / (center - lower);
        let falling = (upper - freq) / (upper - center);
        let weight = rising.min(falling).max(0.);
        let norm = 2. / (upper - lower);
        (weight * norm) as f32
    })
}

/// Computes log-mel spectrogram features for the encoder.
///
/// This matches the `CohereAsrFeatureExtractor` class from Hugging Face
/// Transformers, except that no dither is applied.
struct FeatureExtractor {
    fft: Fft,

    /// Symmetric Hann window of length `WIN_LENGTH`, zero-padded to `N_FFT`.
    window: Vec<f32>,

    /// Mel filter bank with shape `[N_FFT / 2 + 1, N_MELS]`.
    mel_filters: NdTensor<f32, 2>,
}

impl FeatureExtractor {
    fn new() -> Self {
        let pad = (N_FFT - WIN_LENGTH) / 2;
        let window = (0..N_FFT)
            .map(|i| {
                if i < pad || i >= pad + WIN_LENGTH {
                    return 0.;
                }
                let n = (i - pad) as f32;
                let phase = 2. * std::f32::consts::PI * n / (WIN_LENGTH - 1) as f32;
                0.5 - 0.5 * phase.cos()
            })
            .collect();

        FeatureExtractor {
            fft: Fft::new(N_FFT, Direction::Forward),
            window,
            mel_filters: mel_filter_bank(N_FFT, N_MELS, SAMPLE_RATE),
        }
    }

    /// Compute normalized log-mel features for an audio clip.
    ///
    /// Returns `(features, mask)` with shapes `[1, frames, N_MELS]` and
    /// `[1, frames]`. The mask indicates which frames are valid.
    fn compute(&self, audio: &[f32]) -> (NdTensor<f32, 3>, NdTensor<i32, 2>) {
        // Apply pre-emphasis filter to boost high frequencies.
        let emphasized: Vec<f32> = audio
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                if i == 0 {
                    x
                } else {
                    x - PREEMPHASIS * audio[i - 1]
                }
            })
            .collect();

        // Compute the power spectrum using a centered STFT, which pads the
        // audio with `N_FFT / 2` zeros at each end.
        let n_frames = 1 + audio.len() / HOP_LENGTH;
        let n_freqs = N_FFT / 2 + 1;
        let mut power = NdTensor::<f32, 2>::zeros([n_frames, n_freqs]);
        let mut re = vec![0.; N_FFT];
        let mut im = vec![0.; N_FFT];
        let mut scratch = vec![0.; self.fft.scratch_len()];

        for (frame, mut out) in power.axis_iter_mut(0).enumerate() {
            for (k, (re, weight)) in re.iter_mut().zip(&self.window).enumerate() {
                let sample = (frame * HOP_LENGTH + k)
                    .checked_sub(N_FFT / 2)
                    .and_then(|i| emphasized.get(i))
                    .copied()
                    .unwrap_or(0.);
                *re = sample * weight;
            }
            im.fill(0.);
            self.fft.process(&mut re, &mut im, &mut scratch);
            for (i, out) in out.iter_mut().enumerate() {
                *out = re[i] * re[i] + im[i] * im[i];
            }
        }

        // Convert to log-mel scale.
        let mut log_mel = power.matmul(self.mel_filters.as_dyn()).unwrap();
        log_mel.apply(|x| (x + 2f32.powi(-24)).ln());
        let mut log_mel: NdTensor<f32, 2> = log_mel.try_into().unwrap();

        // Normalize each mel bin to zero mean and unit variance over the valid
        // frames. The last frame is excluded as it is mostly padding.
        let n_valid = audio.len() / HOP_LENGTH;
        for mut mel_bin in log_mel.axis_iter_mut(1) {
            let valid = || mel_bin.iter().take(n_valid).copied();
            let mean = valid().sum::<f32>() / n_valid as f32;
            let var = valid().map(|x| (x - mean).powi(2)).sum::<f32>() / (n_valid - 1) as f32;
            let std = var.sqrt();
            for (i, x) in mel_bin.iter_mut().enumerate() {
                *x = if i < n_valid {
                    (*x - mean) / (std + 1e-5)
                } else {
                    0.
                };
            }
        }

        let mask = NdTensor::from_fn([1, n_frames], |[_, i]| (i < n_valid) as i32);
        (log_mel.into_shape([1, n_frames, N_MELS]), mask)
    }
}

/// Split audio into chunks of at most [`MAX_CHUNK_SECS`] seconds.
///
/// Each split is made at the quietest point within the last
/// [`SPLIT_SEARCH_SECS`] seconds of the chunk. Returns the sample ranges of
/// the chunks.
fn split_audio(audio: &[f32]) -> Vec<std::ops::Range<usize>> {
    let chunk_size = (MAX_CHUNK_SECS * SAMPLE_RATE as f32) as usize;
    let search_size = (SPLIT_SEARCH_SECS * SAMPLE_RATE as f32) as usize;

    // Size of the window over which energy is measured (100ms).
    let window = SAMPLE_RATE as usize / 10;

    let mut chunks = Vec::new();
    let mut start = 0;
    while start < audio.len() {
        if start + chunk_size >= audio.len() {
            chunks.push(start..audio.len());
            break;
        }
        // Find the quietest window, excluding the one at the end of the
        // search range, as Hugging Face Transformers does. The search range
        // always contains at least one window.
        let search_start = start + chunk_size - search_size;
        let quietest = audio[search_start..start + chunk_size - window]
            .chunks_exact(window)
            .map(|w| w.iter().map(|x| x * x).sum::<f32>())
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap();
        let split = search_start + quietest * window;
        chunks.push(start..split);
        start = split;
    }
    chunks
}

/// Return true if most letters in `text` are Chinese or Japanese characters.
///
/// These languages are written without spaces between words, so chunks of
/// transcript are joined without spaces.
fn is_mostly_chinese_or_japanese(text: &str) -> bool {
    let is_cjk = |c: char| matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}');
    let (n_letters, n_cjk) = text
        .chars()
        .filter(|c| c.is_alphabetic())
        .fold((0, 0), |(n, n_cjk), c| (n + 1, n_cjk + is_cjk(c) as usize));
    n_letters > 0 && n_cjk * 2 > n_letters
}

/// Recognize speech using Cohere Transcribe 2 [^1].
///
/// First export the model to ONNX using the `export-cohere-transcribe.py`
/// script in this directory:
///
/// ```sh
/// pip install "transformers[torch] @ git+https://github.com/huggingface/transformers" onnx onnxscript
/// python export-cohere-transcribe.py CohereLabs/cohere-transcribe-2.0-nano cohere-transcribe
/// ```
///
/// The audio input must be a 16 kHz WAV file. To convert an existing audio
/// file to this format you can use ffmpeg:
///
/// ```sh
/// ffmpeg -i input.mp3 -ar 16000 -ac 1 audio.wav
/// ```
///
/// Then run the example:
///
/// ```sh
/// cargo run --release --bin cohere_transcribe cohere-transcribe/encoder.onnx cohere-transcribe/decoder.onnx cohere-transcribe/tokenizer.json audio.wav
/// ```
///
/// The language is detected automatically. Use `--language <code>` to
/// specify it, and `--clean` to remove fillers and repetitions.
///
/// [^1]: https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano
fn main() -> Result<(), Box<dyn Error>> {
    let args: Args = argh::from_env();

    if let Some(lang) = &args.language
        && !LANGUAGES.contains(&lang.as_str())
    {
        return Err(format!(
            "unsupported language \"{}\". Supported languages: {}",
            lang,
            LANGUAGES.join(", ")
        )
        .into());
    }

    let encoder = unsafe { Model::load_mmap(args.encoder_model)? };
    let decoder = unsafe { Model::load_mmap(args.decoder_model)? };
    let tokenizer = Tokenizer::from_file(&args.tokenizer_config)?;

    // Construct the decoder prompt. The first token is the word-start marker
    // used by SentencePiece. The remaining tokens specify the task.
    let lang_token = match &args.language {
        Some(lang) => format!("<|{}|>", lang),
        None => "<|unklang|>".to_string(),
    };
    let mode_token = if args.clean {
        "<|clean|>"
    } else {
        "<|verbatim|>"
    };
    let prompt = [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        mode_token,
        &lang_token,
    ]
    .into_iter()
    .map(|tok| tokenizer.get_token_id(tok))
    .collect::<Result<Vec<_>, _>>()?;
    let eos_token = tokenizer.get_token_id("<|endoftext|>")?;

    // The encoder outputs a mask of valid frames, plus pre-computed keys and
    // values for each cross-attention layer in the decoder. These outputs are
    // passed to the decoder inputs with the same names.
    let (encoder_output_ids, decoder_input_ids): (Vec<NodeId>, Vec<NodeId>) = encoder
        .output_ids()
        .iter()
        .map(|&output_id| {
            let name = encoder
                .node_info(output_id)
                .and_then(|info| info.name())
                .ok_or("encoder output has no name")?;
            let decoder_input_id = decoder.node_id(name)?;
            Ok::<_, Box<dyn Error>>((output_id, decoder_input_id))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .unzip();
    let input_features_id = encoder.node_id("input_features")?;
    let attention_mask_id = encoder.node_id("attention_mask")?;

    let features = FeatureExtractor::new();
    let audio = read_wav_file(&args.audio_path)?;

    let start = Instant::now();
    let mut encode_time = Duration::ZERO;
    let mut decode_time = Duration::ZERO;
    let mut transcripts = Vec::new();

    for chunk in split_audio(&audio) {
        // Skip chunks too short to compute feature statistics for (<20ms).
        // These can only occur if the whole input is this short.
        if chunk.len() < 2 * HOP_LENGTH {
            continue;
        }

        let encode_start = Instant::now();
        let (input_features, attention_mask) = features.compute(&audio[chunk.clone()]);
        let encoded: Vec<Value> = encoder.run(
            [
                (input_features_id, input_features.view().into()),
                (attention_mask_id, attention_mask.view().into()),
            ]
            .into(),
            &encoder_output_ids,
            None,
        )?;
        encode_time += encode_start.elapsed();

        let decode_start = Instant::now();
        let generator_config = GeneratorConfig {
            kv_cache_capacity: Some(MAX_TOKENS_PER_CHUNK),
            ..Default::default()
        };
        let mut generator =
            Generator::from_model_config(&decoder, generator_config)?.with_prompt(&prompt);
        for (decoder_input_id, value) in decoder_input_ids.iter().zip(&encoded) {
            generator = generator.with_constant_input(*decoder_input_id, value.into());
        }
        let tokens = generator
            .take(MAX_TOKENS_PER_CHUNK - prompt.len())
            .stop_on_tokens([eos_token])
            .collect::<Result<Vec<_>, _>>()?;
        decode_time += decode_start.elapsed();

        let text = tokenizer.decode(&tokens)?;
        let text = text.trim();

        let start_sec = chunk.start as f32 / SAMPLE_RATE as f32;
        let end_sec = chunk.end as f32 / SAMPLE_RATE as f32;
        println!("[{:.1}s --> {:.1}s] {}", start_sec, end_sec, text);

        if !text.is_empty() {
            transcripts.push(text.to_string());
        }
    }

    // Join the transcripts of chunks of long audio.
    if transcripts.len() > 1 {
        let no_spaces = match args.language.as_deref() {
            Some(lang) => ["ja", "zh"].contains(&lang),
            None => is_mostly_chinese_or_japanese(&transcripts.concat()),
        };
        let separator = if no_spaces { "" } else { " " };
        println!("\n{}", transcripts.join(separator));
    }

    let total_duration = start.elapsed().as_secs_f32();
    let audio_duration = audio.len() as f32 / SAMPLE_RATE as f32;
    println!(
        "\nTranscribed {:.1}s of audio in {:.2}s, {:.1}x real-time (encode: {:.2}s, decode: {:.2}s)",
        audio_duration,
        total_duration,
        audio_duration / total_duration,
        encode_time.as_secs_f32(),
        decode_time.as_secs_f32(),
    );

    Ok(())
}
