// Noise Lab – classical speaker identification with configurable acoustic features.
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "world/dio.h"
#include "world/stonemask.h"

namespace sid {
    constexpr double PI = 3.1415926535897932384626433832795;
    constexpr int TARGET_SR = 16000;
    constexpr int FFT_SIZE = 512;
    constexpr int FRAME_SIZE = 400; // 25 ms at 16 kHz
    constexpr int HOP_SIZE = 160;   // 10 ms at 16 kHz
    constexpr int MIN_MFCC_COUNT = 1;
    constexpr int DEFAULT_MFCC_COUNT = 13;
    constexpr int MAX_MFCC_COUNT = 30;
    constexpr int MIN_MEL_FILTERS = 1;
    constexpr int DEFAULT_MEL_FILTERS = 30;
    constexpr int MAX_MEL_FILTERS = 30;
    constexpr int DELTA_WINDOW = 2;
    constexpr double MIN_F0 = 60.0, MAX_F0 = 500.0;
    constexpr double MIN_PITCH_CORRELATION = 0.45;
    constexpr double MISSING_DESCRIPTOR = std::numeric_limits<double>::quiet_NaN();
    constexpr double DEFAULT_UNKNOWN_THRESHOLD = 0.20;
    constexpr double PROB_TEMPERATURE = 0.075;

    constexpr std::array spectralLabels{
        L"ZCR", L"Центр спектра", L"Граница 85% энергии",
        L"Плоскостность спектра", L"Доля ВЧ-энергии", L"Спектральный поток"
    };

    struct FeatureOptions {
        int mfccCount = DEFAULT_MFCC_COUNT;
        bool delta = true;
        bool delta2 = true;
        bool pitch = true;
        bool pauses = true;
        std::array<bool, spectralLabels.size()> spectral{true, true, true, true, true, true};
        int melFilters = DEFAULT_MEL_FILTERS;
        bool balanceGroups = false;
    };

    std::vector<double> groupScales(const FeatureOptions& options) {
        std::vector<double> scales;
        if (!options.balanceGroups) return scales;
        const auto append = [&](int dimensions) {
            scales.insert(scales.end(), dimensions, 1.0 / std::sqrt(dimensions));
        };
        append(2 * options.mfccCount);
        if (options.delta) append(options.mfccCount);
        if (options.delta2) append(options.mfccCount);
        if (options.pitch) append(4);
        for (bool enabled : options.spectral) if (enabled) append(2);
        if (options.pauses) append(1);
        return scales;
    }

    const char* weightingCode(bool balanceGroups) {
        return balanceGroups ? "group" : "coordinate";
    }

    const char* weightingLabel(bool balanceGroups) {
        return balanceGroups ? "баланс групп" : "равный масштаб координат";
    }

    struct Audio {
        int sampleRate = 0;
        int channels = 0;
        int bitsPerSample = 0;
        std::vector<double> mono;
    };

    static uint16_t u16(const std::vector<uint8_t>& b, size_t p) {
        if (p + 2 > b.size()) throw std::runtime_error("Повреждён WAV: неожиданный конец заголовка");
        return static_cast<uint16_t>(b[p] | (static_cast<uint16_t>(b[p + 1]) << 8));
    }
    static uint32_t u32(const std::vector<uint8_t>& b, size_t p) {
        if (p + 4 > b.size()) throw std::runtime_error("Повреждён WAV: неожиданный конец заголовка");
        return static_cast<uint32_t>(b[p] | (static_cast<uint32_t>(b[p + 1]) << 8) |
            (static_cast<uint32_t>(b[p + 2]) << 16) | (static_cast<uint32_t>(b[p + 3]) << 24));
    }

    static std::string pathUtf8(const std::filesystem::path& path) {
#if defined(_WIN32)
        // std::filesystem::path::u8string() returns std::string in C++17,
        // but std::u8string (char8_t) in C++20. Copy the UTF-8 bytes explicitly
        // so this source builds with either language standard.
        const auto u8 = path.u8string();
        return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
#else
        return path.string();
#endif
    }

    Audio readWav(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Не удалось открыть WAV: " + pathUtf8(path));
        std::vector<uint8_t> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (b.size() < 12)
            throw std::runtime_error("Файл слишком короткий для WAV (меньше 12 байт): " + pathUtf8(path));
        if (std::memcmp(b.data(), "RIFF", 4) != 0 || std::memcmp(b.data() + 8, "WAVE", 4) != 0) {
            std::ostringstream sig;
            sig << std::hex << std::uppercase << std::setfill('0');
            for (size_t i = 0; i < std::min<size_t>(12, b.size()); ++i) {
                if (i) sig << ' ';
                sig << std::setw(2) << static_cast<unsigned>(b[i]);
            }
            const std::string tag(reinterpret_cast<const char*>(b.data()), 4);
            if (tag == "RF64")
                throw std::runtime_error("Файл использует RF64/WAVE; этот формат пока не поддерживается. Пересохраните его как обычный WAV PCM. Путь: " + pathUtf8(path));
            if (tag == "RIFX")
                throw std::runtime_error("Файл использует big-endian RIFX/WAVE; этот вариант пока не поддерживается. Пересохраните его как обычный WAV PCM. Путь: " + pathUtf8(path));
            throw std::runtime_error("Ожидался RIFF/WAVE. Первые 12 байт файла (HEX): " + sig.str() + ". Возможно, это MP3/FLAC или файл с неверным расширением. Путь: " + pathUtf8(path));
        }
        if (b.size() < 44)
            throw std::runtime_error("RIFF/WAVE заголовок неполный (меньше 44 байт): " + pathUtf8(path));

        uint16_t format = 0, channels = 0, bits = 0, blockAlign = 0;
        uint32_t sr = 0;
        size_t dataPos = 0, dataSize = 0;
        bool haveFmt = false, haveData = false;
        for (size_t p = 12; p + 8 <= b.size();) {
            const uint32_t chunkSize = u32(b, p + 4);
            const size_t body = p + 8;
            if (body + static_cast<size_t>(chunkSize) > b.size())
                throw std::runtime_error("Повреждён WAV: размер блока выходит за границы файла");
            if (std::memcmp(b.data() + p, "fmt ", 4) == 0) {
                if (chunkSize < 16) throw std::runtime_error("Некорректный WAV fmt-блок");
                format = u16(b, body);
                channels = u16(b, body + 2);
                sr = u32(b, body + 4);
                blockAlign = u16(b, body + 12);
                bits = u16(b, body + 14);
                // WAVE_FORMAT_EXTENSIBLE: subtype starts at offset 24 in fmt payload.
                if (format == 0xFFFE && chunkSize >= 40) format = u16(b, body + 24);
                haveFmt = true;
            }
            else if (std::memcmp(b.data() + p, "data", 4) == 0) {
                dataPos = body; dataSize = chunkSize; haveData = true;
            }
            p = body + static_cast<size_t>(chunkSize) + (chunkSize & 1u);
        }
        if (!haveFmt || !haveData) throw std::runtime_error("В WAV отсутствует fmt или data блок");
        if (channels == 0 || channels > 32 || sr < 4000 || sr > 384000 || blockAlign == 0)
            throw std::runtime_error("Неподдерживаемые параметры WAV");
        if (!((format == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) ||
            (format == 3 && (bits == 32 || bits == 64))))
            throw std::runtime_error("Поддерживаются PCM 8/16/24/32-bit и IEEE Float 32/64-bit WAV");
        const int bytesPerSample = bits / 8;
        if (blockAlign < channels * bytesPerSample) throw std::runtime_error("Некорректный blockAlign в WAV");
        const size_t frames = dataSize / blockAlign;
        if (frames < static_cast<size_t>(sr / 2))
            throw std::runtime_error("Запись короче 0.5 секунды");
        if (frames > static_cast<size_t>(sr) * 60 * 30) throw std::runtime_error("Запись длиннее 30 минут — ограничение этой версии");

        Audio a; a.sampleRate = static_cast<int>(sr); a.channels = channels; a.bitsPerSample = bits;
        a.mono.resize(frames);
        for (size_t i = 0; i < frames; ++i) {
            double sum = 0.0;
            for (int ch = 0; ch < channels; ++ch) {
                const size_t q = dataPos + i * blockAlign + static_cast<size_t>(ch) * bytesPerSample;
                double x = 0.0;
                if (format == 3) {
                    if (bits == 32) { float v; std::memcpy(&v, b.data() + q, 4); x = std::isfinite(v) ? v : 0.0; }
                    else { double v; std::memcpy(&v, b.data() + q, 8); x = std::isfinite(v) ? v : 0.0; }
                }
                else if (bits == 8) {
                    x = (static_cast<int>(b[q]) - 128) / 128.0;
                }
                else if (bits == 16) {
                    const int16_t v = static_cast<int16_t>(u16(b, q)); x = v / 32768.0;
                }
                else if (bits == 24) {
                    int32_t v = static_cast<int32_t>(b[q] | (b[q + 1] << 8) | (b[q + 2] << 16));
                    if (v & 0x800000) v |= ~0xFFFFFF;
                    x = v / 8388608.0;
                }
                else {
                    const int32_t v = static_cast<int32_t>(u32(b, q)); x = v / 2147483648.0;
                }
                sum += std::max(-1.0, std::min(1.0, x));
            }
            a.mono[i] = sum / channels;
        }
        return a;
    }

    std::vector<double> resample(const std::vector<double>& x, int srcRate, int dstRate) {
        if (srcRate == dstRate) return x;
        if (x.empty()) return {};
        const int divisor = std::gcd(srcRate, dstRate);
        const int up = dstRate / divisor, down = srcRate / divisor;
        const size_t outN = static_cast<size_t>((std::uint64_t{x.size()} * up + down / 2) / down);
        const double nyquist = 0.5 * std::min(srcRate, dstRate);
        const double pass = 0.875 * nyquist, stop = nyquist;
        const double cutoff = 0.5 * (pass + stop) / srcRate; // cycles per input sample
        const double transition = 2.0 * PI * (stop - pass) / srcRate;
        constexpr double designAttenuation = 90.0;
        const int radius = static_cast<int>(std::ceil((designAttenuation - 7.95) / (2.0 * 2.285 * transition)));
        const int taps = 2 * radius + 1;
        constexpr double beta = 0.1102 * (designAttenuation - 8.7);
        const double windowScale = std::cyl_bessel_i(0.0, beta);

        // Exact phases for ordinary sample rates. Interpolate the phase bank for unusual ratios.
        const int phases = std::min(up, 512);
        std::vector<double> bank(static_cast<size_t>(phases + 1) * taps, 0.0);
        for (int phase = 0; phase <= phases; ++phase) {
            double* weights = bank.data() + static_cast<size_t>(phase) * taps;
            const double fraction = static_cast<double>(phase) / phases;
            for (int k = 0; k < taps; ++k) {
                const double d = (k - radius) - fraction;
                const double relative = d / radius;
                if (std::abs(relative) > 1.0) continue;
                const double ideal = d == 0.0 ? 2.0 * cutoff : std::sin(2.0 * PI * cutoff * d) / (PI * d);
                const double window = std::cyl_bessel_i(0.0, beta * std::sqrt(1.0 - relative * relative)) / windowScale;
                weights[k] = ideal * window;
            }
            const double dcGain = std::accumulate(weights, weights + taps, 0.0);
            for (int k = 0; k < taps; ++k) weights[k] /= dcGain;
        }

        std::vector<double> y(outN);
        for (size_t i = 0; i < outN; ++i) {
            const std::uint64_t position = std::uint64_t{i} * down;
            const auto first = static_cast<std::ptrdiff_t>(position / up) - radius;
            const int phasePosition = static_cast<int>(position % up) * phases;
            const double* weights = bank.data() + static_cast<size_t>(phasePosition / up) * taps;
            const int fraction = phasePosition % up;
            const bool inside = first >= 0 && static_cast<size_t>(first) + taps <= x.size();
            if (inside && fraction == 0) {
                y[i] = std::inner_product(weights, weights + taps, x.data() + first, 0.0);
                continue;
            }
            const double alpha = static_cast<double>(fraction) / up;
            double sample = 0.0;
            for (int k = 0; k < taps; ++k) {
                const auto j = static_cast<size_t>(std::clamp(first + k, std::ptrdiff_t{0},
                    static_cast<std::ptrdiff_t>(x.size() - 1)));
                const double w = fraction ? weights[k] + alpha * (weights[taps + k] - weights[k]) : weights[k];
                sample += x[j] * w;
            }
            y[i] = sample;
        }
        return y;
    }

    void fft(std::vector<std::complex<double>>& a) {
        const size_t n = a.size();
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            const double ang = -2.0 * PI / static_cast<double>(len);
            const std::complex<double> wlen(std::cos(ang), std::sin(ang));
            for (size_t i = 0; i < n; i += len) {
                std::complex<double> w(1.0, 0.0);
                for (size_t j = 0; j < len / 2; ++j) {
                    const auto u = a[i + j];
                    const auto v = a[i + j + len / 2] * w;
                    a[i + j] = u + v; a[i + j + len / 2] = u - v; w *= wlen;
                }
            }
        }
    }

    double hzToMel(double hz) { return 2595.0 * std::log10(1.0 + hz / 700.0); }
    double melToHz(double mel) { return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0); }

    struct MelFilter {
        int firstBin = 0;
        std::vector<double> weights;
    };

    struct MelBank {
        std::vector<MelFilter> filters;
        std::array<std::vector<double>, MAX_MFCC_COUNT> dct;
    };
    MelBank makeMelBank(const FeatureOptions& options) {
        const int count = options.melFilters;
        if (count < MIN_MEL_FILTERS || count > MAX_MEL_FILTERS)
            throw std::invalid_argument("Число Mel-фильтров должно быть от 1 до 30");
        if (options.mfccCount < MIN_MFCC_COUNT || options.mfccCount > MAX_MFCC_COUNT)
            throw std::invalid_argument("Число коэффициентов MFCC должно быть от 1 до 30");
        if (options.mfccCount > count)
            throw std::invalid_argument("Число MFCC не может превышать число Mel-фильтров");
        MelBank b;
        b.filters.resize(count);
        for (int n = 0; n < options.mfccCount; ++n) {
            b.dct[n].resize(count);
            for (int m = 0; m < count; ++m)
                b.dct[n][m] = std::cos(PI * n * (m + 0.5) / count);
        }
        const double lo = hzToMel(80.0), hi = hzToMel(7600.0);
        std::vector<int> bins(count + 2);
        for (int i = 0; i < count + 2; ++i) {
            const double m = lo + (hi - lo) * i / (count + 1);
            int k = static_cast<int>(std::floor((FFT_SIZE + 1) * melToHz(m) / TARGET_SR));
            bins[i] = std::max(0, std::min(FFT_SIZE / 2, k));
        }
        for (int m = 0; m < count; ++m) {
            int l = bins[m], c = std::max(bins[m + 1], l + 1), r = std::max(bins[m + 2], c + 1);
            r = std::min(r, FFT_SIZE / 2);
            auto& filter = b.filters[m];
            filter.firstBin = l;
            filter.weights.reserve(r - l + 1);
            for (int k = l; k <= r; ++k) {
                filter.weights.push_back(k < c ?
                    static_cast<double>(k - l) / std::max(1, c - l) :
                    static_cast<double>(r - k) / std::max(1, r - c));
            }
        }
        return b;
    }

    struct Frame {
        std::array<double, MAX_MFCC_COUNT> mfcc{};
        std::array<double, MAX_MFCC_COUNT> delta{};
        std::array<double, MAX_MFCC_COUNT> delta2{};
        double f0 = 0.0;
        double zcr = 0.0, centroid = 0.0, rolloff = 0.0, flatness = 0.0, highRatio = 0.0;
        double flux = MISSING_DESCRIPTOR;
        bool active = false;
    };

    std::array<double, MAX_MFCC_COUNT> calcMfcc(
        const std::vector<double>& power, const MelBank& bank, int mfccCount) {
        std::array<double, MAX_MFCC_COUNT> coefficients{};
        std::array<double, MAX_MEL_FILTERS> logMel{};
        const size_t count = bank.filters.size();
        for (size_t m = 0; m < count; ++m) {
            const auto& filter = bank.filters[m];
            const double energy = std::inner_product(
                filter.weights.begin(), filter.weights.end(), power.begin() + filter.firstBin, 0.0);
            logMel[m] = std::log(std::max(energy, 1e-12));
        }
        for (int n = 0; n < mfccCount; ++n) {
            coefficients[n] = std::inner_product(
                bank.dct[n].begin(), bank.dct[n].end(), logMel.begin(), 0.0);
        }
        return coefficients;
    }

    template<class Getter>
    std::vector<std::array<double, MAX_MFCC_COUNT>> derivative(const std::vector<Frame>& frames, int mfccCount, Getter get) {
        std::vector<std::array<double, MAX_MFCC_COUNT>> out(frames.size());
        constexpr int N = DELTA_WINDOW;
        constexpr double denom = N * (N + 1) * (2 * N + 1) / 3.0; // 2 * sum(n^2)
        size_t first = 0;
        while (first < frames.size()) {
            if (!frames[first].active) {
                ++first;
                continue;
            }
            size_t end = first + 1;
            while (end < frames.size() && frames[end].active) ++end;
            // Repeat the edge of this active run instead of crossing a quiet gap.
            for (size_t t = first; t < end; ++t) {
                for (int c = 0; c < mfccCount; ++c) {
                    double sum = 0.0;
                    for (int n = 1; n <= N; ++n) {
                        const size_t p = std::min(t + n, end - 1);
                        const size_t q = t - std::min(t - first, static_cast<size_t>(n));
                        sum += n * (get(frames[p])[c] - get(frames[q])[c]);
                    }
                    out[t][c] = sum / denom;
                }
            }
            first = end;
        }
        return out;
    }

    double median(std::vector<double> v) {
        if (v.empty()) return 0.0;
        const size_t n = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + n, v.end());
        double m = v[n];
        if (v.size() % 2 == 0) { std::nth_element(v.begin(), v.begin() + n - 1, v.end()); m = 0.5 * (m + v[n - 1]); }
        return m;
    }

    const std::array<double, FRAME_SIZE>& hannWindow() {
        static const auto window = [] {
            std::array<double, FRAME_SIZE> values{};
            for (int i = 0; i < FRAME_SIZE; ++i)
                values[i] = 0.5 - 0.5 * std::cos(2.0 * PI * i / (FRAME_SIZE - 1));
            return values;
        }();
        return window;
    }

    bool hasPeriodicSupport(const std::vector<double>& signal, size_t center, double frequency) {
        const double period = TARGET_SR / frequency;
        const auto lag = static_cast<size_t>(period);
        const double fraction = period - lag;
        const size_t span = FRAME_SIZE + lag + 1;
        if (signal.size() < span) return false;
        const size_t start = std::min(center - std::min(center, span / 2), signal.size() - span);
        const double* samples = signal.data() + start;
        double sx = 0.0, sy = 0.0, xx = 0.0, yy = 0.0, xy = 0.0;
        for (size_t i = 0; i < FRAME_SIZE; ++i) {
            const double x = samples[i], first = samples[i + lag];
            const double y = first + fraction * (samples[i + lag + 1] - first);
            sx += x; sy += y;
            xx += x * x; yy += y * y; xy += x * y;
        }
        const double vx = xx - sx * sx / FRAME_SIZE, vy = yy - sy * sy / FRAME_SIZE;
        const double covariance = xy - sx * sy / FRAME_SIZE;
        return vx > 0.0 && vy > 0.0 && covariance >= MIN_PITCH_CORRELATION * std::sqrt(vx * vy);
    }

    std::vector<double> estimatePitch(const std::vector<double>& signal, size_t frames) {
        // Put both the 12.5 ms first frame center and the 10 ms hop on the DIO grid.
        constexpr int pitchHop = std::gcd(HOP_SIZE, FRAME_SIZE / 2);
        constexpr int first = FRAME_SIZE / 2 / pitchHop;
        constexpr int step = HOP_SIZE / pitchHop;
        DioOption options;
        InitializeDioOption(&options);
        options.f0_floor = MIN_F0;
        options.f0_ceil = MAX_F0;
        options.frame_period = 1000.0 * pitchHop / TARGET_SR;
        const int length = static_cast<int>(signal.size());
        const int pitchFrames = GetSamplesForDIO(TARGET_SR, length, options.frame_period);
        std::vector<double> times(pitchFrames), candidates(pitchFrames);
        Dio(signal.data(), length, TARGET_SR, &options, times.data(), candidates.data());

        std::vector<double> centerTimes(frames), centerCandidates(frames), refined(frames);
        for (size_t t = 0; t < frames; ++t) {
            const size_t index = first + t * step;
            centerTimes[t] = times[index];
            centerCandidates[t] = candidates[index];
        }
        StoneMask(signal.data(), length, TARGET_SR, centerTimes.data(), centerCandidates.data(),
            static_cast<int>(frames), refined.data());
        for (size_t t = 0; t < frames; ++t) {
            const double value = refined[t];
            if (!std::isfinite(value) || value < MIN_F0 || value > MAX_F0 ||
                !hasPeriodicSupport(signal, t * HOP_SIZE + FRAME_SIZE / 2, value))
                refined[t] = 0.0;
        }
        return refined;
    }

    double spectralFlatness(const std::vector<double>& power) {
        constexpr double floor = 1e-18;
        double sum = 0.0, logSum = 0.0;
        for (size_t k = 1; k < power.size(); ++k) {
            const double value = std::max(power[k], floor);
            sum += value;
            logSum += std::log(value);
        }
        const auto count = static_cast<double>(power.size() - 1);
        return std::min(1.0, std::exp(logSum / count) / (sum / count));
    }

    double spectralFlux(const std::vector<double>& current, const std::vector<double>& previous) {
        double squared = 0.0;
        for (size_t k = 0; k < current.size(); ++k) {
            const double difference = current[k] - previous[k];
            squared += difference * difference;
        }
        return std::sqrt(squared);
    }

    struct SpectrumEnergy {
        double centroid = 0.0, rolloff = 0.0, highRatio = 0.0, rawTotal = 0.0;
    };

    SpectrumEnergy spectralEnergy(const std::vector<double>& power) {
        const size_t nyquistBin = power.size() - 1;
        const auto energy = [&](size_t k) {
            // Interior positive frequencies have a matching negative-frequency bin.
            return (k == 0 || k == nyquistBin) ? power[k] : 2.0 * power[k];
        };
        SpectrumEnergy result;
        double total = 0.0, firstMoment = 0.0, high = 0.0;
        for (size_t k = 0; k <= nyquistBin; ++k) {
            const double value = energy(k);
            total += value;
            result.rawTotal += power[k];
            firstMoment += k * value;
            if (static_cast<double>(k) * TARGET_SR / FFT_SIZE >= 3000.0) high += value;
        }
        if (total <= 0.0) return result;
        result.centroid = firstMoment / (total * nyquistBin);
        result.highRatio = high / total;
        double cumulative = 0.0;
        for (size_t k = 0; k <= nyquistBin; ++k) {
            cumulative += energy(k);
            if (cumulative < 0.85 * total) continue;
            result.rolloff = static_cast<double>(k) / nyquistBin;
            break;
        }
        return result;
    }

    struct Embedding {
        std::vector<double> x;
        double durationSec = 0.0;
        size_t activeFrames = 0;
        double meanF0 = 0.0, medianF0 = 0.0, voicedRatio = 0.0, pauseRatio = 0.0;
    };

    struct AnalysisStopped {};
    constexpr int COMMON_FEATURES = 4 + 2 * static_cast<int>(spectralLabels.size()) + 1;

    std::vector<double> loadSignal(const std::filesystem::path& path) {
        Audio audio = readWav(path);
        return resample(audio.mono, audio.sampleRate, TARGET_SR);
    }

    Embedding extractEmbedding(std::vector<double> x, const FeatureOptions& options,
        const MelBank& bank, const Embedding* common = nullptr,
        const std::atomic<bool>* stop = nullptr) {
        const int mfccCount = options.mfccCount;
        const bool useSpectral = !common && std::any_of(options.spectral.begin(), options.spectral.end(),
            [](bool enabled) { return enabled; });
        if (x.size() < FRAME_SIZE) throw std::runtime_error("Слишком короткая запись для анализа");
        // Remove DC offset.
        const double dc = std::accumulate(x.begin(), x.end(), 0.0) / x.size();
        for (double& v : x) v -= dc;
        const size_t nFrames = 1 + (x.size() - FRAME_SIZE) / HOP_SIZE;
        std::vector<double> rms(nFrames);
        double maxRms = 0.0;
        for (size_t t = 0; t < nFrames; ++t) {
            double s = 0.0; const size_t st = t * HOP_SIZE;
            for (int i = 0; i < FRAME_SIZE; ++i) s += x[st + i] * x[st + i];
            rms[t] = std::sqrt(s / FRAME_SIZE); maxRms = std::max(maxRms, rms[t]);
        }
        if (maxRms < 1e-4) throw std::runtime_error("Запись практически беззвучная");
        const double activityThreshold = std::max(0.0015, maxRms * 0.07);
        double activeSq = 0.0; size_t activeN = 0;
        for (size_t t = 0; t < nFrames; ++t) if (rms[t] >= activityThreshold) { activeSq += rms[t] * rms[t]; ++activeN; }
        if (activeN < 12) throw std::runtime_error("Недостаточно активной речи");
        const double activeRms = std::sqrt(activeSq / activeN);
        const double gain = std::max(0.05, std::min(30.0, 0.10 / std::max(activeRms, 1e-8)));
        for (double& v : x) v *= gain;
        if (stop && stop->load(std::memory_order_relaxed)) throw AnalysisStopped{};
        const auto pitch = !common && options.pitch ? estimatePitch(x, nFrames) : std::vector<double>{};

        std::vector<Frame> frames(nFrames);
        std::vector<double> magnitude(FFT_SIZE / 2 + 1), prevMagnitude(FFT_SIZE / 2 + 1);
        bool havePrevMagnitude = false;
        const auto& win = hannWindow();

        std::vector<double> raw(FRAME_SIZE);
        std::vector<std::complex<double>> spec(FFT_SIZE);
        std::vector<double> power(FFT_SIZE / 2 + 1);
        for (size_t t = 0; t < nFrames; ++t) {
            if (stop && stop->load(std::memory_order_relaxed)) throw AnalysisStopped{};
            Frame& fr = frames[t]; fr.active = rms[t] >= activityThreshold;
            if (!fr.active) {
                havePrevMagnitude = false;
                continue;
            }
            const size_t st = t * HOP_SIZE;
            for (int i = 0; i < FRAME_SIZE; ++i) {
                raw[i] = x[st + i];
            }
            std::fill(spec.begin() + FRAME_SIZE, spec.end(), std::complex<double>{});
            double prePrev = 0.0;
            for (int i = 0; i < FRAME_SIZE; ++i) {
                const double pre = raw[i] - 0.97 * prePrev; prePrev = raw[i];
                spec[i] = { pre * win[i], 0.0 };
            }
            fft(spec);
            for (size_t k = 0; k < power.size(); ++k) power[k] = std::norm(spec[k]);
            fr.mfcc = calcMfcc(power, bank, mfccCount);
            if (!pitch.empty()) fr.f0 = pitch[t];
            if (!useSpectral) continue;

            for (int i = 1; i < FRAME_SIZE; ++i) {
                if ((raw[i] >= 0.0) != (raw[i - 1] >= 0.0)) ++fr.zcr;
            }
            fr.zcr /= FRAME_SIZE - 1;
            const auto distribution = spectralEnergy(power);
            fr.centroid = distribution.centroid;
            fr.rolloff = distribution.rolloff;
            fr.highRatio = distribution.highRatio;
            fr.flatness = spectralFlatness(power);
            if (distribution.rawTotal > 0.0) {
                for (size_t k = 0; k < magnitude.size(); ++k) magnitude[k] = std::sqrt(power[k] / distribution.rawTotal);
                if (havePrevMagnitude) fr.flux = spectralFlux(magnitude, prevMagnitude);
                prevMagnitude.swap(magnitude);
            }
            havePrevMagnitude = distribution.rawTotal > 0.0;
        }
        if (options.delta || options.delta2) {
            const auto delta = derivative(frames, mfccCount,
                [](const Frame& frame) -> const auto& { return frame.mfcc; });
            for (size_t t = 0; t < frames.size(); ++t) frames[t].delta = delta[t];
        }
        if (options.delta2) {
            const auto delta2 = derivative(frames, mfccCount,
                [](const Frame& frame) -> const auto& { return frame.delta; });
            for (size_t t = 0; t < frames.size(); ++t) frames[t].delta2 = delta2[t];
        }

        std::vector<size_t> active;
        std::vector<double> f0s;
        double voiced = 0.0, pause = 0.0;
        for (size_t t = 0; t < frames.size(); ++t) {
            if (frames[t].active) { active.push_back(t); if (frames[t].f0 > 0) { f0s.push_back(frames[t].f0); voiced += 1.0; } }
            else pause += 1.0;
        }
        Embedding e; e.durationSec = static_cast<double>(x.size()) / TARGET_SR; e.activeFrames = active.size();
        e.voicedRatio = voiced / active.size(); e.pauseRatio = pause / frames.size();
        if (!f0s.empty()) { e.meanF0 = std::accumulate(f0s.begin(), f0s.end(), 0.0) / f0s.size(); e.medianF0 = median(f0s); }

        auto addMeanStd = [&](auto getter) {
            double mean = 0.0, sumSquared = 0.0;
            size_t observed = 0;
            for (size_t i : active) {
                const double value = getter(frames[i]);
                if (std::isnan(value)) continue;
                const double delta = value - mean;
                mean += delta / ++observed;
                sumSquared += delta * (value - mean);
            }
            e.x.push_back(observed ? mean : MISSING_DESCRIPTOR);
            e.x.push_back(observed ? std::sqrt(std::max(0.0, sumSquared / observed)) : MISSING_DESCRIPTOR);
        };
        e.x.reserve(4 * mfccCount + COMMON_FEATURES);
        for (int c = 0; c < mfccCount; ++c)
            addMeanStd([c](const Frame& frame) { return frame.mfcc[c]; });

        const auto addMeanAbs = [&](auto feature) {
            for (int c = 0; c < mfccCount; ++c) {
                double sum = 0.0;
                for (size_t i : active) sum += std::abs((frames[i].*feature)[c]);
                e.x.push_back(sum / active.size());
            }
        };
        if (options.delta) addMeanAbs(&Frame::delta);
        if (options.delta2) addMeanAbs(&Frame::delta2);

        if (common) {
            e.meanF0 = common->meanF0;
            e.medianF0 = common->medianF0;
            e.voicedRatio = common->voicedRatio;
            e.pauseRatio = common->pauseRatio;
            e.x.insert(e.x.end(), common->x.end() - COMMON_FEATURES, common->x.end());
            return e;
        }

        if (options.pitch) {
            std::vector<double> logPitch;
            for (double f : f0s) logPitch.push_back(std::log(f));
            const double mean = logPitch.empty() ? MISSING_DESCRIPTOR :
                std::accumulate(logPitch.begin(), logPitch.end(), 0.0) / logPitch.size();
            double squared = 0.0;
            for (double value : logPitch) squared += (value - mean) * (value - mean);
            e.x.push_back(mean);
            e.x.push_back(logPitch.empty() ? MISSING_DESCRIPTOR : std::sqrt(squared / logPitch.size()));
            e.x.push_back(logPitch.empty() ? MISSING_DESCRIPTOR : std::log(e.medianF0));
            e.x.push_back(e.voicedRatio);
        }
        constexpr std::array spectralFeatures{
            &Frame::zcr, &Frame::centroid, &Frame::rolloff,
            &Frame::flatness, &Frame::highRatio, &Frame::flux
        };
        static_assert(spectralFeatures.size() == spectralLabels.size());
        for (size_t i = 0; i < spectralFeatures.size(); ++i) {
            if (options.spectral[i]) {
                const auto feature = spectralFeatures[i];
                addMeanStd([feature](const Frame& frame) { return frame.*feature; });
            }
        }
        if (options.pauses) e.x.push_back(e.pauseRatio);
        for (double v : e.x) if (std::isinf(v)) throw std::runtime_error("Получен некорректный акустический признак");
        return e;
    }

    struct Recording { std::filesystem::path path; std::string speaker; bool isReference = false; Embedding emb; };
    struct Scaler { std::vector<double> mean, sd; };
    struct Model { std::string name; std::vector<double> centroid; size_t recordings = 0; };
    struct Prediction { std::string name; double similarity = 0.0; double probability = 0.0; };
    struct Result {
        std::vector<Prediction> people;
        double unknownProbability = 0.0;
        double bestSimilarity = -1.0;
        std::string bestName;
        bool isUnknown = true;
    };

    std::string keyName(const std::string& s) {
        std::string k = s;
        std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return k;
    }

    auto findRecording(std::vector<Recording>& catalog, const std::filesystem::path& path) {
        return std::find_if(catalog.begin(), catalog.end(), [&](const Recording& recording) {
            std::error_code error;
            return recording.path == path || std::filesystem::equivalent(recording.path, path, error);
        });
    }

    std::vector<Recording> recordingsInFolder(const std::filesystem::path& folder) {
        std::vector<Recording> recordings;
        std::vector<std::filesystem::path> wavs;
        for (const auto& entry : std::filesystem::directory_iterator(folder)) {
            if (keyName(pathUtf8(entry.path().extension())) == ".wav" && entry.is_regular_file())
                wavs.push_back(entry.path());
        }
        std::sort(wavs.begin(), wavs.end());
        for (const auto& path : wavs) {
            const auto parent = path.parent_path();
            const auto name = parent.has_filename() ? parent.filename() : parent;
            recordings.push_back({path, pathUtf8(name), false, {}});
        }
        return recordings;
    }

    struct FolderImportResult {
        size_t added = 0;
        size_t renamed = 0;
        size_t unchanged = 0;
        std::optional<size_t> firstChanged;
    };

    FolderImportResult importFolder(std::vector<Recording>& catalog, const std::filesystem::path& folder) {
        std::vector<std::filesystem::path> subfolders;
        for (const auto& entry : std::filesystem::directory_iterator(folder)) {
            if (entry.is_directory() && !entry.is_symlink()) subfolders.push_back(entry.path());
        }
        std::sort(subfolders.begin(), subfolders.end());

        auto imported = recordingsInFolder(folder);
        for (const auto& subfolder : subfolders) {
            auto recordings = recordingsInFolder(subfolder);
            imported.insert(imported.end(), std::make_move_iterator(recordings.begin()),
                std::make_move_iterator(recordings.end()));
        }
        if (imported.empty())
            throw std::invalid_argument("В папке и её ближайших подпапках нет WAV");

        FolderImportResult result;
        auto updated = catalog;
        updated.reserve(catalog.size() + imported.size());
        for (auto& recording : imported) {
            const auto existing = findRecording(updated, recording.path);
            if (existing == updated.end()) {
                if (!result.firstChanged) result.firstChanged = updated.size();
                updated.push_back(std::move(recording));
                ++result.added;
            }
            else if (existing->speaker != recording.speaker) {
                if (!result.firstChanged) result.firstChanged = existing - updated.begin();
                if (keyName(existing->speaker) != keyName(recording.speaker))
                    existing->isReference = false;
                existing->speaker = std::move(recording.speaker);
                ++result.renamed;
            }
            else {
                ++result.unchanged;
            }
        }
        catalog.swap(updated);
        return result;
    }

    Scaler fitScaler(const std::vector<Recording>& recs, const std::vector<size_t>& ids) {
        if (ids.empty()) throw std::runtime_error("Нет обучающих записей");
        const size_t d = recs[ids[0]].emb.x.size();
        Scaler sc; sc.mean.assign(d, 0.0); sc.sd.assign(d, 1.0);

        // Balance speakers: each person's complete set contributes equal total weight,
        // so a person with many files does not dominate feature scaling.
        std::map<std::string, size_t> counts;
        for (size_t id : ids) ++counts[keyName(recs[id].speaker)];
        std::vector<double> weights;
        weights.reserve(ids.size());
        std::vector<double> observedWeight(d, 0.0);
        for (size_t id : ids) {
            if (recs[id].emb.x.size() != d) throw std::runtime_error("Несовпадает размер вектора признаков");
            const double w = 1.0 / static_cast<double>(counts[keyName(recs[id].speaker)]);
            weights.push_back(w);
            for (size_t j = 0; j < d; ++j) {
                const double value = recs[id].emb.x[j];
                if (std::isnan(value)) continue;
                observedWeight[j] += w;
                sc.mean[j] += w * value;
            }
        }
        for (size_t j = 0; j < d; ++j) {
            if (observedWeight[j] == 0.0) {
                sc.sd[j] = std::numeric_limits<double>::infinity();
                continue;
            }
            sc.mean[j] /= observedWeight[j];
            double variance = 0.0;
            for (size_t i = 0; i < ids.size(); ++i) {
                const double z = recs[ids[i]].emb.x[j] - sc.mean[j];
                if (!std::isnan(z)) variance += weights[i] * z * z;
            }
            sc.sd[j] = std::max(1e-5, std::sqrt(variance / observedWeight[j]));
        }
        return sc;
    }
    std::vector<double> standardize(const std::vector<double>& x, const Scaler& sc,
        const std::vector<double>& scales = {}) {
        std::vector<double> z(x.size());
        for (size_t j = 0; j < x.size(); ++j) {
            if (std::isnan(x[j])) continue; // Training-mean imputation gives a z-score of zero.
            z[j] = std::clamp((x[j] - sc.mean[j]) / sc.sd[j], -4.0, 4.0);
            if (!scales.empty()) z[j] *= scales[j];
        }
        return z;
    }
    double cosine(const std::vector<double>& a, const std::vector<double>& b) {
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
        if (na < 1e-15 || nb < 1e-15) return 0.0;
        return dot / std::sqrt(na * nb);
    }
    std::vector<Model> trainModels(const std::vector<Recording>& recs, const std::vector<size_t>& ids,
        const Scaler& sc, bool normalize = true, const std::vector<double>& scales = {}) {
        struct WeightedSample { std::vector<double> features; double weight = 1.0; };
        std::map<std::string, std::vector<WeightedSample>> grouped;
        std::map<std::string, std::string> display;
        for (size_t id : ids) {
            const std::string k = keyName(recs[id].speaker);
            if (k.empty()) continue;
            // Each speaker can have one selected reference recording; it remains one
            // sample but contributes 3x to that speaker's centroid.
            const double weight = recs[id].isReference ? 3.0 : 1.0;
            grouped[k].push_back({ standardize(recs[id].emb.x, sc, scales), weight });
            display[k] = recs[id].speaker;
        }
        std::vector<Model> models;
        for (const auto& kv : grouped) {
            Model m;
            m.name = display[kv.first];
            m.recordings = kv.second.size();
            m.centroid.assign(kv.second[0].features.size(), 0.0);
            double totalWeight = 0.0;
            for (const auto& sample : kv.second) {
                totalWeight += sample.weight;
                for (size_t j = 0; j < sample.features.size(); ++j)
                    m.centroid[j] += sample.weight * sample.features[j];
            }
            for (double& v : m.centroid) v /= std::max(1e-12, totalWeight);
            if (normalize) {
                double n = 0.0;
                for (double v : m.centroid) n += v * v;
                n = std::sqrt(n);
                if (n > 1e-12) for (double& v : m.centroid) v /= n;
            }
            models.push_back(std::move(m));
        }
        return models;
    }
    struct ValidationResult { size_t tested = 0; size_t correct = 0; };
    ValidationResult leaveOneRecordingOut(const std::vector<Recording>& recs,
        const std::vector<double>& scales = {}) {
        ValidationResult vr;
        if (recs.size() < 3) return vr;
        std::map<std::string, size_t> counts;
        for (const auto& r : recs) ++counts[keyName(r.speaker)];
        for (size_t held = 0; held < recs.size(); ++held) {
            if (counts[keyName(recs[held].speaker)] < 2) continue; // no independent test if only one file exists for this person
            std::vector<size_t> trainIds;
            std::set<std::string> trainPeople;
            for (size_t j = 0; j < recs.size(); ++j) if (j != held) {
                trainIds.push_back(j);
                trainPeople.insert(keyName(recs[j].speaker));
            }
            if (trainPeople.size() < 2) continue;
            const Scaler sc = fitScaler(recs, trainIds);
            const auto models = trainModels(recs, trainIds, sc, true, scales);
            auto q = standardize(recs[held].emb.x, sc, scales);
            double qn = 0.0; for (double v : q) qn += v * v; qn = std::sqrt(qn);
            if (qn > 1e-12) for (double& v : q) v /= qn;
            double best = -2.0; std::string bestName;
            for (const auto& m : models) { const double s = cosine(q, m.centroid); if (s > best) { best = s; bestName = m.name; } }
            ++vr.tested;
            if (keyName(bestName) == keyName(recs[held].speaker)) ++vr.correct;
        }
        return vr;
    }

    Result classify(const std::vector<Recording>& recs, const Embedding& query, double threshold,
        const std::vector<double>& scales = {}) {
        if (!std::isfinite(threshold) || threshold < -1.0 || threshold > 1.0)
            throw std::runtime_error("Порог сходства должен быть конечным числом от -1 до 1");
        std::vector<size_t> ids(recs.size()); std::iota(ids.begin(), ids.end(), 0);
        Scaler sc = fitScaler(recs, ids);
        auto models = trainModels(recs, ids, sc, true, scales);
        if (models.empty()) throw std::runtime_error("Не удалось построить модели говорящих");
        auto q = standardize(query.x, sc, scales);
        double qn = 0.0;
        for (double v : q) qn += v * v;
        qn = std::sqrt(qn);
        if (qn > 1e-12) for (double& v : q) v /= qn;

        Result r;
        for (const auto& m : models) {
            const double sim = cosine(q, m.centroid);
            r.people.push_back({ m.name, std::clamp(sim, -1.0, 1.0) });
        }
        std::stable_sort(r.people.begin(), r.people.end(), [](const Prediction& a, const Prediction& b) {
            return a.similarity > b.similarity;
            });

        r.bestSimilarity = r.people.front().similarity;
        r.bestName = r.people.front().name;
        r.isUnknown = r.bestSimilarity < threshold;

        // Preserve the original heuristic scores for display, including the unknown class.
        double sum = 1.0;
        for (auto& person : r.people) {
            const double logit = std::clamp((person.similarity - threshold) / PROB_TEMPERATURE,
                -20.0, 20.0);
            person.probability = std::exp(logit);
            sum += person.probability;
        }
        r.unknownProbability = 100.0 / sum;
        for (auto& person : r.people) person.probability = 100.0 * person.probability / sum;
        return r;
    }
    struct ExperimentOptions {
        FeatureOptions features;
        double threshold = DEFAULT_UNKNOWN_THRESHOLD;
        bool validate = true;
    };

    struct RunResult {
        Embedding query;
        ValidationResult validation;
        Result classification;
        size_t speakers = 0;
    };

    size_t validateCatalog(const std::vector<Recording>& catalog, const std::filesystem::path& queryPath) {
        std::set<std::string> speakers;
        for (const auto& recording : catalog) {
            if (recording.speaker.empty()) throw std::invalid_argument("Укажите имена говорящих");
            std::error_code pathError;
            if (recording.path == queryPath ||
                std::filesystem::equivalent(recording.path, queryPath, pathError))
                throw std::invalid_argument("Выберите для проверки WAV, которого нет в каталоге");
            speakers.insert(keyName(recording.speaker));
        }
        if (speakers.size() < 2)
            throw std::invalid_argument("Добавьте записи как минимум двух говорящих");
        return speakers.size();
    }

    struct FileStamp {
        std::uintmax_t size;
        std::filesystem::file_time_type modified;

        bool operator==(const FileStamp& other) const {
            return size == other.size && modified == other.modified;
        }
    };

    FileStamp fileStamp(const std::filesystem::path& path) {
        return {std::filesystem::file_size(path), std::filesystem::last_write_time(path)};
    }

    // All-feature layout: static MFCC, delta, delta2, F0, spectral pairs, pauses.
    Embedding selectFeatures(const Embedding& full, const FeatureOptions& options) {
        const int mel = options.melFilters;
        const int count = options.mfccCount;
        Embedding result = full;
        result.x.clear();
        const auto append = [&](int first, int length) {
            result.x.insert(result.x.end(), full.x.begin() + first, full.x.begin() + first + length);
        };
        append(0, 2 * count);
        if (options.delta) append(2 * mel, count);
        if (options.delta2) append(3 * mel, count);
        if (options.pitch) append(4 * mel, 4);
        else result.meanF0 = result.medianF0 = result.voicedRatio = 0.0;
        for (size_t i = 0; i < options.spectral.size(); ++i)
            if (options.spectral[i]) append(4 * mel + 4 + 2 * static_cast<int>(i), 2);
        if (options.pauses) append(4 * mel + COMMON_FEATURES - 1, 1);
        return result;
    }

    class FeatureCache {
        struct Record {
            FileStamp stamp;
            std::map<int, Embedding> banks;
        };
        std::map<std::filesystem::path, Record> records;
        std::map<int, MelBank> melBanks;

    public:
        void retain(const std::vector<Recording>& catalog, const std::filesystem::path& query) {
            std::set<std::filesystem::path> paths{query};
            for (const auto& recording : catalog) paths.insert(recording.path);
            for (auto it = records.begin(); it != records.end();) {
                if (paths.count(it->first)) ++it;
                else it = records.erase(it);
            }
        }

        const std::map<int, Embedding>& prepare(const std::filesystem::path& path, int first, int last,
            const std::atomic<bool>* stop = nullptr) {
            try {
                const auto stamp = fileStamp(path);
                auto entry = records.find(path);
                if (entry != records.end() && !(entry->second.stamp == stamp)) {
                    records.erase(entry);
                    entry = records.end();
                }
                if (entry == records.end()) entry = records.emplace(path, Record{stamp, {}}).first;
                auto& embeddings = entry->second.banks;
                std::vector<double> signal;
                for (int mel = first; mel <= last; ++mel) {
                    if (stop && stop->load(std::memory_order_relaxed)) throw AnalysisStopped{};
                    if (embeddings.count(mel)) continue;
                    if (signal.empty()) signal = loadSignal(path);
                    FeatureOptions full;
                    full.melFilters = full.mfccCount = mel;
                    auto bank = melBanks.find(mel);
                    if (bank == melBanks.end())
                        bank = melBanks.emplace(mel, makeMelBank(full)).first;
                    const auto* common = embeddings.empty() ? nullptr : &embeddings.begin()->second;
                    auto embedding = extractEmbedding(signal, full, bank->second, common, stop);
                    embeddings.emplace(mel, std::move(embedding));
                }
                if (!signal.empty() && !(fileStamp(path) == stamp)) {
                    records.erase(path);
                    throw std::runtime_error("WAV изменился во время обработки");
                }
                return embeddings;
            }
            catch (const std::exception& error) {
                throw std::runtime_error(pathUtf8(path.filename()) + ": " + error.what());
            }
        }
    };

    RunResult analyze(std::vector<Recording> catalog, const std::filesystem::path& queryPath,
        const ExperimentOptions& options, FeatureCache& cache) {
        RunResult result;
        result.speakers = validateCatalog(catalog, queryPath);
        const auto& features = options.features;
        if (features.melFilters < MIN_MEL_FILTERS || features.melFilters > MAX_MEL_FILTERS ||
            features.mfccCount < MIN_MFCC_COUNT || features.mfccCount > features.melFilters)
            throw std::invalid_argument("Требуется 1 ≤ MFCC ≤ Mel ≤ 30");
        cache.retain(catalog, queryPath);
        const auto analyzeFile = [&](const std::filesystem::path& path) {
            int mel = features.melFilters;
            return selectFeatures(cache.prepare(path, mel, mel).at(mel), features);
        };

        result.query = analyzeFile(queryPath);
        for (auto& recording : catalog) recording.emb = analyzeFile(recording.path);
        const auto scales = groupScales(features);
        if (options.validate) result.validation = leaveOneRecordingOut(catalog, scales);
        result.classification = classify(catalog, result.query, options.threshold, scales);
        return result;
    }


    constexpr unsigned FEATURE_MASK_COUNT = 1u << (4 + spectralLabels.size());
    constexpr size_t SWEEP_COUNT = MAX_MEL_FILTERS * (MAX_MEL_FILTERS + 1) / 2 * FEATURE_MASK_COUNT;

    struct SweepProgress {
        std::atomic<bool> stop{false};
        std::atomic<size_t> files{0};
        std::atomic<size_t> rows{0};
    };

    struct ScoreTerms {
        double dot = 0.0;
        double query2 = 0.0;
        double model2 = 0.0;

        ScoreTerms operator+(const ScoreTerms& rhs) const {
            return {dot + rhs.dot, query2 + rhs.query2, model2 + rhs.model2};
        }

        double similarity() const {
            // The ordinary classifier first normalizes nonzero vectors.
            if (query2 <= 1e-24 || model2 <= 1e-24) return 0.0;
            return std::clamp(dot / std::sqrt(query2 * model2), -1.0, 1.0);
        }
    };

    std::vector<double> sweepScores(const std::vector<double>& query, const std::vector<Model>& models,
        int mel, int mfcc, bool balanceGroups = false) {
        const size_t speakers = models.size();
        std::vector<double> scores(FEATURE_MASK_COUNT * speakers);
        for (size_t speaker = 0; speaker < speakers; ++speaker) {
            const auto& model = models[speaker].centroid;
            const auto terms = [&](int start, int count) {
                ScoreTerms sum;
                for (int i = start; i < start + count; ++i) {
                    sum.dot += query[i] * model[i];
                    sum.query2 += query[i] * query[i];
                    sum.model2 += model[i] * model[i];
                }
                if (balanceGroups) {
                    sum.dot /= count;
                    sum.query2 /= count;
                    sum.model2 /= count;
                }
                return sum;
            };
            std::array<ScoreTerms, 4 + spectralLabels.size()> optional;
            optional[0] = terms(2 * mel, mfcc);
            optional[1] = terms(3 * mel, mfcc);
            optional[2] = terms(4 * mel, 4);
            optional[3] = terms(4 * mel + COMMON_FEATURES - 1, 1);
            for (size_t i = 0; i < spectralLabels.size(); ++i)
                optional[4 + i] = terms(4 * mel + 4 + 2 * static_cast<int>(i), 2);

            std::array<ScoreTerms, FEATURE_MASK_COUNT> groups;
            groups[0] = terms(0, 2 * mfcc);
            // Each block adds a single feature to each mask already computed.
            unsigned block = 1;
            for (const auto& feature : optional) {
                for (unsigned mask = 0; mask < block; ++mask)
                    groups[block + mask] = groups[mask] + feature;
                block *= 2;
            }
            for (unsigned mask = 0; mask < FEATURE_MASK_COUNT; ++mask)
                scores[mask * speakers + speaker] = groups[mask].similarity();
        }
        return scores;
    }

    std::string tsvText(std::string text) {
        for (char& c : text) if (c == '\t' || c == '\r' || c == '\n') c = ' ';
        return text;
    }

    struct SweepInputs {
        std::vector<std::pair<std::filesystem::path, FileStamp>> files;
        std::string header;

        void checkUnchanged() const {
            for (const auto& [path, stamp] : files)
                if (!(fileStamp(path) == stamp))
                    throw std::runtime_error("WAV изменился во время перебора: " + pathUtf8(path.filename()));
        }
    };

    std::map<std::string, std::string> speakerNames(const std::vector<Recording>& catalog) {
        std::map<std::string, std::string> names;
        for (const auto& recording : catalog) names[keyName(recording.speaker)] = recording.speaker;
        return names;
    }

    std::pair<SweepInputs, std::uint64_t> snapshotInputs(const std::vector<Recording>& catalog,
        const std::filesystem::path* query, const std::string& expected, const char* version,
        bool balanceGroups) {
        SweepInputs inputs;
        std::uint64_t signature = UINT64_C(14695981039346656037);
        const auto hash = [&](const std::string& value) {
            for (unsigned char c : value) {
                signature ^= c;
                signature *= UINT64_C(1099511628211);
            }
            signature ^= 255;
            signature *= UINT64_C(1099511628211);
        };
        const auto addFile = [&](const std::filesystem::path& path) {
            const auto stamp = fileStamp(path);
            hash(pathUtf8(std::filesystem::absolute(path).lexically_normal()));
            hash(std::to_string(stamp.size));
            hash(std::to_string(stamp.modified.time_since_epoch().count()));
            inputs.files.emplace_back(path, stamp);
        };
        hash(version);
        hash(weightingCode(balanceGroups));
        hash(expected);
        if (query) addFile(*query);
        for (const auto& record : catalog) {
            addFile(record.path);
            hash(record.speaker);
            hash(record.isReference ? "1" : "0");
        }

        return {std::move(inputs), signature};
    }

    SweepInputs sweepInputs(const std::vector<Recording>& catalog, const std::filesystem::path& query,
        const std::string& expected, const std::map<std::string, std::string>& names, bool balanceGroups) {
        auto [inputs, signature] = snapshotInputs(catalog, &query, expected, "NoiseLab exhaustive v3", balanceGroups);
        std::ostringstream out;
        out << "\xEF\xBB\xBF# NoiseLab sweep v3\t" << std::hex << signature << std::dec
            << "\tWAV: " << tsvText(pathUtf8(query.filename()))
            << "\tЗаписей каталога: " << catalog.size()
            << "\tОжидаемый: " << tsvText(expected)
            << "\tВариантов: " << SWEEP_COUNT << '\t' << weightingCode(balanceGroups) << '\n'
            << "№\tMel\tMFCC\tМаска\tДельта\tДельта-дельта\tF0\tПаузы";
        for (const auto* label : {"ZCR", "Центр спектра", "Граница 85% энергии",
                "Плоскостность спектра", "Доля ВЧ-энергии", "Спектральный поток"})
            out << '\t' << label;
        out << "\tЛидер\tСходство лидера\tВторой\tСходство второго\tОтрыв"
            << "\tОжидаемый ранг\tСходство с ожидаемым\tСовпадение";
        for (const auto& [key, name] : names) out << "\tСходство: " << tsvText(name);
        out << '\n';
        inputs.header = out.str();
        return inputs;
    }

    size_t resumeSweep(const std::filesystem::path& path, const std::string& header) {
        if (!std::filesystem::exists(path)) return 0;

        std::ifstream in(path, std::ios::binary);
        std::string found(header.size(), '\0');
        if (!in.read(found.data(), static_cast<std::streamsize>(found.size())) || found != header)
            throw std::runtime_error("Этот TSV относится к другому набору записей или настроек отчёта. Укажите новый файл");

        size_t rows = 0;
        std::uintmax_t intactBytes = header.size();
        const size_t columnsStart = header.rfind('\n', header.size() - 2) + 1;
        const auto separators = std::count(header.begin() + columnsStart, header.end(), '\t');
        bool partialLine = false;
        std::string line;
        while (std::getline(in, line)) {
            if (in.eof()) {
                partialLine = true;
                break;
            }
            const auto id = std::to_string(rows + 1) + '\t';
            if (line.compare(0, id.size(), id) != 0 || rows == SWEEP_COUNT ||
                std::count(line.begin(), line.end(), '\t') != separators)
                throw std::runtime_error("В TSV нарушена нумерация строк. Укажите новый файл");
            ++rows;
            intactBytes += line.size() + 1;
        }
        if (!in.eof()) throw std::runtime_error("Не удалось прочитать TSV");
        in.close();
        if (partialLine) std::filesystem::resize_file(path, intactBytes);
        return rows;
    }

    void saveSweepRow(std::ostream& out, size_t row, int mel, int mfcc, unsigned mask,
        const std::vector<Model>& models, const double* scores, std::optional<size_t> expectedIndex) {
        out << row << '\t' << mel << '\t' << mfcc << '\t' << mask;
        for (unsigned bit = 1; bit < FEATURE_MASK_COUNT; bit <<= 1)
            out << '\t' << ((mask & bit) ? 1 : 0);
        size_t first = 0, second = 1;
        if (scores[second] > scores[first]) std::swap(first, second);
        for (size_t i = 2; i < models.size(); ++i) {
            if (scores[i] > scores[first]) {
                second = first;
                first = i;
            }
            else if (scores[i] > scores[second]) second = i;
        }
        out << '\t' << tsvText(models[first].name) << '\t' << scores[first]
            << '\t' << tsvText(models[second].name) << '\t' << scores[second]
            << '\t' << scores[first] - scores[second];
        if (expectedIndex) {
            const auto wanted = *expectedIndex;
            size_t rank = 1;
            for (size_t i = 0; i < models.size(); ++i)
                if (scores[i] > scores[wanted] || (scores[i] == scores[wanted] && i < wanted))
                    ++rank;
            out << '\t' << rank << '\t' << scores[wanted] << '\t' << (rank == 1 ? 1 : 0);
        }
        else out << "\t\t\t";
        for (size_t i = 0; i < models.size(); ++i) out << '\t' << scores[i];
        out << '\n';
    }

    size_t runSweep(std::vector<Recording> catalog, const std::filesystem::path& query,
        const std::filesystem::path& target, const std::string& expected,
        FeatureCache& cache, SweepProgress& progress, bool balanceGroups) {
        validateCatalog(catalog, query);
        const auto names = speakerNames(catalog);
        std::optional<size_t> expectedIndex;
        if (!expected.empty()) {
            const auto found = names.find(keyName(expected));
            if (found == names.end())
                throw std::invalid_argument("Ожидаемое имя должно совпадать с именем в каталоге");
            expectedIndex = static_cast<size_t>(std::distance(names.begin(), found));
        }

        const auto inputs = sweepInputs(catalog, query, expected, names, balanceGroups);
        const bool existing = std::filesystem::exists(target);
        const size_t saved = resumeSweep(target, inputs.header);
        progress.rows.store(saved, std::memory_order_relaxed);
        if (saved == SWEEP_COUNT) return saved;

        std::ofstream out(target, std::ios::binary | std::ios::app);
        if (!out) throw std::runtime_error("Не удалось открыть TSV для записи");
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.imbue(std::locale::classic());
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        if (!existing) {
            out << inputs.header;
            out.flush();
        }

        try {
            cache.retain(catalog, query);
            std::vector<const std::map<int, Embedding>*> prepared;
            prepared.reserve(inputs.files.size());
            for (const auto& [path, stamp] : inputs.files) {
                if (!(fileStamp(path) == stamp)) throw std::runtime_error("Исходный WAV изменился");
                prepared.push_back(&cache.prepare(path, MIN_MEL_FILTERS, MAX_MEL_FILTERS, &progress.stop));
                progress.files.store(prepared.size(), std::memory_order_relaxed);
            }

            std::vector<size_t> ids(catalog.size());
            std::iota(ids.begin(), ids.end(), 0);
            size_t row = 0;
            size_t written = saved;
            for (int mel = MIN_MEL_FILTERS; mel <= MAX_MEL_FILTERS; ++mel) {
                if (progress.stop.load(std::memory_order_relaxed)) throw AnalysisStopped{};
                const size_t melEnd = row + mel * FEATURE_MASK_COUNT;
                if (melEnd <= saved) {
                    row = melEnd;
                    continue;
                }
                inputs.checkUnchanged();
                for (size_t i = 0; i < catalog.size(); ++i) catalog[i].emb = prepared[i + 1]->at(mel);
                const auto scaler = fitScaler(catalog, ids);
                const auto models = trainModels(catalog, ids, scaler, false);
                const auto standardized = standardize(prepared.front()->at(mel).x, scaler);
                for (int mfcc = MIN_MFCC_COUNT; mfcc <= mel; ++mfcc) {
                    if (row + FEATURE_MASK_COUNT <= saved) {
                        row += FEATURE_MASK_COUNT;
                        continue;
                    }
                    if (progress.stop.load(std::memory_order_relaxed)) throw AnalysisStopped{};
                    const auto scores = sweepScores(standardized, models, mel, mfcc, balanceGroups);
                    for (unsigned mask = 0; mask < FEATURE_MASK_COUNT; ++mask) {
                        if (++row <= saved) continue;
                        saveSweepRow(out, row, mel, mfcc, mask, models,
                            scores.data() + mask * models.size(), expectedIndex);
                    }
                    out.flush();
                    written = row;
                    progress.rows.store(written, std::memory_order_relaxed);
                }
            }
            inputs.checkUnchanged();
            out.close();
            return written;
        }
        catch (const AnalysisStopped&) {
            out.close();
            return progress.rows.load(std::memory_order_relaxed);
        }
    }





    struct CatalogFold {
        size_t held;
        size_t speaker;
        double weight;
        std::vector<size_t> training;
    };

    std::vector<CatalogFold> catalogFolds(const std::vector<Recording>& catalog,
        const std::map<std::string, std::string>& names) {
        if (names.size() < 2)
            throw std::invalid_argument("Для перебора базы добавьте не менее двух говорящих");
        std::map<std::string, size_t> counts;
        for (const auto& recording : catalog) {
            if (recording.speaker.empty())
                throw std::invalid_argument("В каталоге есть запись без имени говорящего");
            ++counts[keyName(recording.speaker)];
        }
        const auto evaluatedSpeakers = std::count_if(counts.begin(), counts.end(),
            [](const auto& pair) { return pair.second >= 2; });
        if (!evaluatedSpeakers)
            throw std::invalid_argument("Нужны хотя бы две разные записи одного говорящего");

        std::vector<CatalogFold> folds;
        for (size_t held = 0; held < catalog.size(); ++held) {
            const auto key = keyName(catalog[held].speaker);
            const auto count = counts.at(key);
            if (count < 2) continue;
            const size_t speaker = static_cast<size_t>(std::distance(names.begin(), names.find(key)));
            CatalogFold fold{held, speaker, 1.0 / (count * static_cast<double>(evaluatedSpeakers)), {}};
            fold.training.reserve(catalog.size() - 1);
            for (size_t i = 0; i < catalog.size(); ++i)
                if (i != held) fold.training.push_back(i);
            folds.push_back(std::move(fold));
        }
        return folds;
    }

    SweepInputs catalogSweepInputs(const std::vector<Recording>& catalog,
        const std::map<std::string, std::string>& names, const std::vector<CatalogFold>& folds,
        bool balanceGroups) {
        auto [inputs, signature] = snapshotInputs(catalog, nullptr, "", "NoiseLab dataset v3", balanceGroups);
        std::ostringstream header;
        header << "\xEF\xBB\xBF# NoiseLab dataset v3\t" << std::hex << signature << std::dec
            << '\t' << SWEEP_COUNT << '\t' << catalog.size() << '\n'
            << "# weighting\t" << weightingCode(balanceGroups) << '\n';
        size_t speaker = 0;
        for (const auto& entry : names)
            header << "# speaker\t" << ++speaker << '\t' << tsvText(entry.second) << '\n';
        std::vector<bool> evaluated(catalog.size(), false);
        for (size_t i = 0; i < folds.size(); ++i) {
            const auto& fold = folds[i];
            evaluated[fold.held] = true;
            header << "# file\t" << i + 1 << '\t' << fold.speaker + 1 << '\t'
                << tsvText(pathUtf8(catalog[fold.held].path.filename())) << '\n';
        }
        for (size_t i = 0; i < catalog.size(); ++i) {
            if (!evaluated[i]) {
                header << "# singleton\t" << tsvText(catalog[i].speaker) << '\t'
                    << tsvText(pathUtf8(catalog[i].path.filename())) << '\n';
            }
        }
        header << "index\tmel\tmfcc\tmask\tcorrect\ttested\tmacro_accuracy\tmean_margin\tmin_margin";
        for (size_t i = 1; i <= folds.size(); ++i)
            header << "\twinner_" << i << "\tmargin_" << i;
        header << '\n';
        inputs.header = header.str();
        return inputs;
    }

    struct FoldModel {
        std::vector<double> query;
        std::vector<Model> models;
    };

    std::vector<FoldModel> buildFoldModels(const std::vector<Recording>& catalog,
        const std::vector<CatalogFold>& folds) {
        std::vector<FoldModel> models;
        models.reserve(folds.size());
        for (const auto& fold : folds) {
            const auto scaler = fitScaler(catalog, fold.training);
            models.push_back({standardize(catalog[fold.held].emb.x, scaler),
                trainModels(catalog, fold.training, scaler, false)});
        }
        return models;
    }

    void saveCatalogRow(std::ostream& out, size_t row, int mel, int mfcc, unsigned mask,
        const std::vector<CatalogFold>& folds, const std::vector<std::vector<double>>& scores,
        size_t speakers, std::vector<std::pair<size_t, double>>& detail) {
        size_t correct = 0;
        double macro = 0.0, sum = 0.0;
        double worst = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < folds.size(); ++i) {
            const double* scoresForFile = scores[i].data() + mask * speakers;
            const size_t expected = folds[i].speaker;
            const auto winner = static_cast<size_t>(std::max_element(
                scoresForFile, scoresForFile + speakers) - scoresForFile);
            double bestRival = -1.0;
            for (size_t person = 0; person < speakers; ++person)
                if (person != expected) bestRival = std::max(bestRival, scoresForFile[person]);
            const double margin = scoresForFile[expected] - bestRival;
            detail[i] = {winner + 1, margin};
            if (winner == expected) {
                ++correct;
                macro += folds[i].weight;
            }
            sum += margin;
            worst = std::min(worst, margin);
        }
        out << row << '\t' << mel << '\t' << mfcc << '\t' << mask << '\t'
            << correct << '\t' << folds.size() << '\t' << std::min(macro, 1.0) << '\t'
            << sum / folds.size() << '\t' << worst;
        for (const auto& [winner, margin] : detail) out << '\t' << winner << '\t' << margin;
        out << '\n';
    }

    size_t runCatalogSweep(std::vector<Recording> catalog, const std::filesystem::path& target,
        FeatureCache& cache, SweepProgress& progress, bool balanceGroups) {
        const auto names = speakerNames(catalog);
        const auto folds = catalogFolds(catalog, names);
        const auto inputs = catalogSweepInputs(catalog, names, folds, balanceGroups);
        const bool existing = std::filesystem::exists(target);
        const size_t saved = resumeSweep(target, inputs.header);
        progress.rows.store(saved, std::memory_order_relaxed);
        if (saved == SWEEP_COUNT) return saved;

        std::ofstream out(target, std::ios::binary | std::ios::app);
        if (!out) throw std::runtime_error("Не удалось открыть TSV для записи");
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.imbue(std::locale::classic());
        out << std::setprecision(9);
        if (!existing) {
            out << inputs.header;
            out.flush();
        }

        try {
            cache.retain(catalog, {});
            std::vector<const std::map<int, Embedding>*> prepared;
            prepared.reserve(inputs.files.size());
            for (const auto& [path, stamp] : inputs.files) {
                if (!(fileStamp(path) == stamp)) throw std::runtime_error("Исходный WAV изменился");
                prepared.push_back(&cache.prepare(path, MIN_MEL_FILTERS, MAX_MEL_FILTERS, &progress.stop));
                progress.files.store(prepared.size(), std::memory_order_relaxed);
            }

            std::vector<std::vector<double>> scores(folds.size());
            std::vector<std::pair<size_t, double>> detail(folds.size());
            size_t row = 0;
            for (int mel = MIN_MEL_FILTERS; mel <= MAX_MEL_FILTERS; ++mel) {
                if (progress.stop.load(std::memory_order_relaxed)) throw AnalysisStopped{};
                const size_t melEnd = row + mel * FEATURE_MASK_COUNT;
                if (melEnd <= saved) {
                    row = melEnd;
                    continue;
                }
                inputs.checkUnchanged();
                for (size_t i = 0; i < catalog.size(); ++i) catalog[i].emb = prepared[i]->at(mel);
                const auto models = buildFoldModels(catalog, folds);
                for (int mfcc = MIN_MFCC_COUNT; mfcc <= mel; ++mfcc) {
                    if (row + FEATURE_MASK_COUNT <= saved) {
                        row += FEATURE_MASK_COUNT;
                        continue;
                    }
                    if (progress.stop.load(std::memory_order_relaxed)) throw AnalysisStopped{};
                    for (size_t i = 0; i < folds.size(); ++i)
                        scores[i] = sweepScores(models[i].query, models[i].models, mel, mfcc, balanceGroups);
                    for (unsigned mask = 0; mask < FEATURE_MASK_COUNT; ++mask) {
                        if (++row > saved)
                            saveCatalogRow(out, row, mel, mfcc, mask, folds, scores, names.size(), detail);
                    }
                    out.flush();
                    progress.rows.store(row, std::memory_order_relaxed);
                }
            }
            inputs.checkUnchanged();
            out.close();
            return row;
        }
        catch (const AnalysisStopped&) {
            out.close();
            return progress.rows.load(std::memory_order_relaxed);
        }
    }


    void splitTsv(std::string_view line, std::vector<std::string_view>& fields) {
        fields.clear();
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        for (;;) {
            const size_t tab = line.find('\t');
            fields.push_back(line.substr(0, tab));
            if (tab == std::string_view::npos) return;
            line.remove_prefix(tab + 1);
        }
    }

    template<class Number>
    Number tsvNumber(std::string_view text) {
        if (text.empty()) throw std::runtime_error("Пустое число в TSV");
        Number value{};
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, value);
        if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value))
            throw std::runtime_error("Некорректное число в TSV");
        return value;
    }

    struct SummarySetting {
        int mel = 0, mfcc = 0;
        unsigned mask = 0;
    };

    struct SummaryRow {
        bool correct = false;
        double margin = 0.0;
    };

    class SweepReader {
        std::filesystem::path path;
        std::ifstream in;
        std::string line;
        std::vector<std::string_view> fields;
        size_t expectedColumn = 0;
        size_t fieldCount = 0;

        [[noreturn]] void fail(const std::string& message) const {
            throw std::runtime_error(pathUtf8(path.filename()) + ": " + message);
        }

    public:
        std::string wav;
        std::string expected;
        std::string format;
        bool balanceGroups = false;
        size_t catalogSize = 0;
        std::vector<std::string> candidates;

        SweepReader(const std::filesystem::path& input, const std::string& fallback)
            : path(input), in(input, std::ios::binary) {
            if (!std::getline(in, line)) fail("Не удалось открыть TSV");
            if (line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
            splitTsv(line, fields);
            constexpr std::string_view wavPrefix = "WAV: ";
            constexpr std::string_view catalogPrefix = "Записей каталога: ";
            constexpr std::string_view expectedPrefix = "Ожидаемый: ";
            const bool legacy = fields.size() == 6 && fields[0] == "# NoiseLab sweep v1";
            const bool withWeights = fields.size() == 7 &&
                (fields[0] == "# NoiseLab sweep v2" || fields[0] == "# NoiseLab sweep v3") &&
                (fields[6] == "group" || fields[6] == "coordinate");
            if (fields[0].substr(0, 18) == "# NoiseLab dataset")
                fail("Это TSV от «Перебора базы…». Откройте его кнопкой «Сводка по базе…»");
            if ((!legacy && !withWeights) ||
                fields[2].substr(0, wavPrefix.size()) != wavPrefix ||
                fields[3].substr(0, catalogPrefix.size()) != catalogPrefix ||
                fields[4].substr(0, expectedPrefix.size()) != expectedPrefix)
                fail("Ожидался исходный TSV полного перебора Noise Lab");
            format = fields[0];
            balanceGroups = withWeights && fields[6] == "group";
            wav = fields[2].substr(wavPrefix.size());
            catalogSize = tsvNumber<size_t>(fields[3].substr(catalogPrefix.size()));
            expected = fields[4].substr(expectedPrefix.size());
            if (expected.empty()) expected = fallback;
            if (expected.empty())
                fail("В TSV нет ожидаемого имени. Укажите его в окне Noise Lab");

            if (!std::getline(in, line)) fail("Нет заголовка столбцов");
            splitTsv(line, fields);
            constexpr size_t firstCandidate = 22;
            constexpr std::string_view scorePrefix = "Сходство: ";
            if (fields.size() < firstCandidate + 2 || fields[0] != "№" ||
                fields[1] != "Mel" || fields[2] != "MFCC" || fields[3] != "Маска" ||
                fields[14] != "Лидер" || fields[15] != "Сходство лидера" ||
                fields[17] != "Сходство второго")
                fail("Неизвестный набор столбцов");
            fieldCount = fields.size();
            const auto expectedKey = keyName(expected);
            for (size_t i = firstCandidate; i < fieldCount; ++i) {
                if (fields[i].substr(0, scorePrefix.size()) != scorePrefix)
                    fail("Не найдено сходство кандидата в заголовке");
                candidates.emplace_back(fields[i].substr(scorePrefix.size()));
                if (keyName(candidates.back()) == expectedKey) {
                    if (expectedColumn) fail("Ожидаемое имя неоднозначно");
                    expectedColumn = i;
                }
            }
            if (!expectedColumn) fail("Ожидаемого имени нет среди кандидатов");
            expected = candidates[expectedColumn - firstCandidate];
        }

        bool next(size_t id, const SummarySetting& setting, SummaryRow& output) {
            if (!std::getline(in, line) || in.eof()) {
                if (in.bad()) fail("Ошибка чтения TSV");
                return false;
            }
            splitTsv(line, fields);
            try {
                if (fields.size() != fieldCount || tsvNumber<size_t>(fields[0]) != id ||
                    tsvNumber<int>(fields[1]) != setting.mel || tsvNumber<int>(fields[2]) != setting.mfcc ||
                    tsvNumber<unsigned>(fields[3]) != setting.mask)
                    throw std::runtime_error("Порядок или число столбцов изменились");
                output.correct = fields[14] == expected;
                const double score = tsvNumber<double>(fields[expectedColumn]);
                const double rival = tsvNumber<double>(fields[output.correct ? 17 : 15]);
                if (std::abs(score) > 1.0 || std::abs(rival) > 1.0)
                    throw std::runtime_error("Сходство вне диапазона от −1 до 1");
                output.margin = score - rival;
                return true;
            }
            catch (const std::exception& error) {
                fail("строка " + std::to_string(id) + ": " + error.what());
            }
        }
    };

    struct SummaryMetrics {
        size_t correct = 0;
        double margin = 0.0;
    };

    struct SummaryEntry {
        SummarySetting setting;
        SummaryMetrics metrics;
    };

    bool betterSummary(const SummaryEntry& a, const SummaryEntry& b) {
        if (a.metrics.correct != b.metrics.correct) return a.metrics.correct > b.metrics.correct;
        return a.metrics.margin > b.metrics.margin;
    }

    std::string maskLabel(unsigned mask) {
        constexpr std::array<const char*, 10> names{
            "Δ", "Δ²", "F0", "паузы", "ZCR", "центр", "85%", "плоскостность", "ВЧ", "поток"
        };
        static_assert(FEATURE_MASK_COUNT == (1u << names.size()));
        if (mask == 0) return "только MFCC";
        if (mask == FEATURE_MASK_COUNT - 1) return "все признаки";
        std::string label;
        for (size_t i = 0; i < names.size(); ++i) {
            if (mask & (1u << i)) {
                if (!label.empty()) label += ", ";
                label += names[i];
            }
        }
        return label;
    }

    std::string summarizeSweeps(const std::vector<std::filesystem::path>& paths,
        const std::string& fallback) {
        if (paths.empty()) throw std::invalid_argument("Выберите хотя бы один TSV");
        std::vector<SweepReader> readers;
        readers.reserve(paths.size());
        for (size_t i = 0; i < paths.size(); ++i) {
            const auto& path = paths[i];
            for (size_t previous = 0; previous < i; ++previous) {
                std::error_code error;
                if (paths[previous].lexically_normal() == path.lexically_normal() ||
                    std::filesystem::equivalent(paths[previous], path, error))
                    throw std::invalid_argument("Один и тот же TSV выбран несколько раз");
            }
            auto& reader = readers.emplace_back(path, fallback);
            if (reader.format != readers.front().format || reader.balanceGroups != readers.front().balanceGroups)
                throw std::invalid_argument("Для общей сводки выберите TSV одной версии и с одинаковым режимом весов");
            if (reader.candidates != readers.front().candidates ||
                reader.catalogSize != readers.front().catalogSize)
                throw std::invalid_argument("Для общей сводки нужны одинаковый список кандидатов и объём каталога");
        }
        const size_t runs = readers.size();
        std::vector<SummaryEntry> top;
        top.reserve(21);
        std::vector<SummaryEntry> controls;
        struct Effect {
            size_t pairs = 0;
            double correctChange = 0.0;
            double marginChange = 0.0;
        };
        std::array<Effect, 4 + spectralLabels.size()> effects{};
        std::array<SummaryMetrics, FEATURE_MASK_COUNT> currentPair{};
        size_t compared = 0;
        size_t allCorrect = 0;
        bool available = true;
        for (int mel = MIN_MEL_FILTERS; mel <= MAX_MEL_FILTERS && available; ++mel) {
            for (int mfcc = MIN_MFCC_COUNT; mfcc <= mel && available; ++mfcc) {
                for (unsigned mask = 0; mask < FEATURE_MASK_COUNT && available; ++mask) {
                    const SummarySetting setting{mel, mfcc, mask};
                    SummaryMetrics total;
                    for (auto& reader : readers) {
                        SummaryRow row;
                        if (!reader.next(compared + 1, setting, row)) {
                            available = false;
                            break;
                        }
                        if (row.correct) ++total.correct;
                        total.margin += row.margin;
                    }
                    if (!available) break;
                    ++compared;
                    if (total.correct == runs) ++allCorrect;

                    const SummaryEntry entry{setting, total};
                    const auto pos = std::upper_bound(top.begin(), top.end(), entry, betterSummary);
                    if (top.size() < 20 || pos != top.end()) {
                        top.insert(pos, entry);
                        if (top.size() > 20) top.pop_back();
                    }
                    if (mel == 30 && mfcc == 13 && (mask == 0 || mask == FEATURE_MASK_COUNT - 1))
                        controls.push_back(entry);
                    else if (mask == FEATURE_MASK_COUNT - 1 &&
                        ((mfcc == 13 && (mel == 13 || mel == 20 || mel == 26)) ||
                         (mel == 30 && (mfcc == 1 || mfcc == 5 || mfcc == 20 || mfcc == 30))))
                        controls.push_back(entry);

                    currentPair[mask] = total;
                    for (size_t bit = 0; bit < effects.size(); ++bit) {
                        const unsigned flag = 1u << bit;
                        if (!(mask & flag)) continue;
                        const auto& off = currentPair[mask ^ flag];
                        auto& effect = effects[bit];
                        ++effect.pairs;
                        effect.correctChange += static_cast<double>(total.correct) - off.correct;
                        effect.marginChange += total.margin - off.margin;
                    }
                }
            }
        }
        if (!compared) throw std::runtime_error("Нет общей завершённой строки для сравнения");

        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << "СВОДКА ПЕРЕБОРА\r\nФайлов: " << runs
            << " · вариантов: " << compared << '/' << SWEEP_COUNT
            << " · правильно на всех WAV: " << allCorrect << "\r\n";
        if (compared < SWEEP_COUNT)
            out << "Учтены только строки, которые успели записаться во всех выбранных TSV.\r\n";
        out << "Веса: " << weightingLabel(readers.front().balanceGroups) << "\r\n";
        for (const auto& reader : readers)
            out << "  " << reader.wav << " → " << reader.expected << "\r\n";
        out << "\r\nРейтинг по числу правильных ответов, затем по среднему отрыву.\r\n"
            << "Отрыв = сходство ожидаемого говорящего минус сходство лучшего соперника.\r\n";
        out << std::fixed << std::setprecision(3);
        const auto displayedMargin = [](double value) {
            return std::abs(value) < 0.0005 ? 0.0 : value;
        };
        const auto print = [&](const SummaryEntry& entry) {
            out << entry.setting.mel << " Mel / " << entry.setting.mfcc << " MFCC"
                << "  |  " << entry.metrics.correct << '/' << runs
                << "  |  отрыв " << std::showpos << displayedMargin(entry.metrics.margin / runs) << std::noshowpos
                << "  |  маска " << entry.setting.mask << " · " << maskLabel(entry.setting.mask) << "\r\n";
        };
        out << "\r\nЛучшие настройки\r\n";
        for (const auto& entry : top) print(entry);
        out << "\r\nБазовые режимы и контрольные точки ползунков\r\n";
        for (const auto& entry : controls) print(entry);
        if (controls.empty()) out << "Контрольные точки пока отсутствуют в записанных строках.\r\n";
        out << "\r\nВлияние галочек (включено минус выключено при остальных равных)\r\n";
        for (size_t bit = 0; bit < effects.size(); ++bit) {
            const auto& effect = effects[bit];
            const double tests = static_cast<double>(effect.pairs) * runs;
            if (!tests) continue;
            out << maskLabel(1u << bit) << "  |  правильных "
                << std::showpos << std::setprecision(2) << 100.0 * effect.correctChange / tests
                << " п.п.  |  отрыв " << std::setprecision(3) << displayedMargin(effect.marginChange / tests)
                << std::noshowpos << "  |  пар " << effect.pairs << "\r\n";
        }
        return out.str();
    }


    struct CatalogEntry {
        SummarySetting setting;
        size_t correct = 0;
        double macro = 0, margin = 0, minimum = 0;
        auto rank() const { return std::tie(macro, correct, margin, minimum); }
    };

    struct CatalogEffect {
        size_t pairs = 0;
        double macro = 0, micro = 0, margin = 0, minimum = 0;
    };

    struct CatalogMask {
        size_t count = 0;
        double macro = 0, margin = 0;
        CatalogEntry best{};
    };

    struct CatalogReport {
        static constexpr size_t featureCount = 10;
        static constexpr size_t correlationSize = 2 + featureCount + 4;
        size_t rows = 0, perfect = 0;
        double correctSum = 0;
        std::string weights;
        std::vector<std::string> speakers, files, singletons;
        std::vector<size_t> expected, speakerTests, bestHits;
        std::vector<std::pair<size_t, double>> bestDetails, baselineDetails;
        std::vector<CatalogEntry> top, controls;
        std::vector<size_t> histogram;
        std::array<CatalogEffect, featureCount> effects{};
        std::array<CatalogMask, FEATURE_MASK_COUNT> masks{};
        std::array<std::array<std::optional<double>, MAX_MFCC_COUNT>, MAX_MEL_FILTERS> heat{};
        std::array<double, correlationSize> sums{};
        std::array<std::array<double, correlationSize>, correlationSize> products{};
    };

    CatalogReport readCatalogReport(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        std::string line;
        std::vector<std::string_view> fields;
        const auto fail = [&](const std::string& reason) {
            return std::runtime_error(pathUtf8(path.filename()) + ": " + reason);
        };
        if (!std::getline(in, line)) throw fail("Не удалось прочитать TSV");
        if (line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
        splitTsv(line, fields);
        const bool legacy = fields[0] == "# NoiseLab dataset v1";
        if (fields.size() != 4 ||
            (!legacy && fields[0] != "# NoiseLab dataset v2" && fields[0] != "# NoiseLab dataset v3"))
            throw fail("Выберите исходный TSV, сохранённый кнопкой «Перебор базы…»");
        if (tsvNumber<size_t>(fields[2]) != SWEEP_COUNT)
            throw fail("Формат содержит другое число настроек");
        const size_t catalogSize = tsvNumber<size_t>(fields[3]);
        CatalogReport report;
        auto [weights, speakers, files, expected, singletons] =
            std::tie(report.weights, report.speakers, report.files, report.expected, report.singletons);
        weights = legacy ? "coordinate" : "";
        while (std::getline(in, line) && !line.empty() && line.front() == '#') {
            splitTsv(line, fields);
            if (fields[0] == "# weighting" && fields.size() == 2 && weights.empty() &&
                (fields[1] == "coordinate" || fields[1] == "group")) {
                weights = fields[1];
            }
            else if (fields[0] == "# speaker" && fields.size() == 3 &&
                tsvNumber<size_t>(fields[1]) == speakers.size() + 1) {
                speakers.emplace_back(fields[2]);
            }
            else if (fields[0] == "# file" && fields.size() == 4 &&
                tsvNumber<size_t>(fields[1]) == expected.size() + 1) {
                expected.push_back(tsvNumber<size_t>(fields[2]));
                files.emplace_back(fields[3]);
            }
            else if (fields[0] == "# singleton" && fields.size() == 3) {
                singletons.push_back(std::string(fields[1]) + " — " + std::string(fields[2]));
            }
            else throw fail("Некорректные сведения о каталоге");
        }
        const size_t tested = expected.size();
        if (!in || weights.empty() || speakers.size() < 2 || !tested ||
            tested + singletons.size() != catalogSize ||
            std::any_of(expected.begin(), expected.end(),
                [&](size_t id) { return id == 0 || id > speakers.size(); }))
            throw fail("Неполные сведения о каталоге");
        splitTsv(line, fields);
        constexpr std::array<std::string_view, 9> header{
            "index", "mel", "mfcc", "mask", "correct", "tested",
            "macro_accuracy", "mean_margin", "min_margin"
        };
        const size_t width = header.size() + 2 * tested;
        if (fields.size() != width || !std::equal(header.begin(), header.end(), fields.begin()))
            throw fail("Столбцы TSV не совпадают с форматом перебора базы");
        for (size_t i = 0; i < tested; ++i) {
            const auto number = std::to_string(i + 1);
            if (fields[header.size() + 2 * i] != "winner_" + number ||
                fields[header.size() + 2 * i + 1] != "margin_" + number)
                throw fail("Неверные столбцы с результатами WAV");
        }

        std::array<CatalogEntry, FEATURE_MASK_COUNT> block{};
        auto [rows, perfect, correctSum, top, controls, effects, speakerTests, bestHits] =
            std::tie(report.rows, report.perfect, report.correctSum, report.top,
                report.controls, report.effects, report.speakerTests, report.bestHits);
        static_assert(FEATURE_MASK_COUNT == (1u << CatalogReport::featureCount));
        speakerTests.resize(speakers.size());
        bestHits.resize(speakers.size());
        report.histogram.resize(tested + 1);
        top.reserve(31);
        for (size_t id : expected) ++speakerTests[id - 1];
        const auto readDetails = [&](const CatalogEntry& entry,
            std::vector<std::pair<size_t, double>>& details) {
            details.clear();
            size_t correct = 0;
            for (size_t i = 0; i < tested; ++i) {
                const auto winner = tsvNumber<size_t>(fields[header.size() + 2 * i]);
                const auto margin = tsvNumber<double>(fields[header.size() + 2 * i + 1]);
                if (!winner || winner > speakers.size() || margin < -2 || margin > 2)
                    throw fail("Некорректный результат WAV в строке " + std::to_string(rows));
                details.emplace_back(winner, margin);
                correct += winner == expected[i];
            }
            if (correct != entry.correct)
                throw fail("Число верных ответов не совпадает с результатами WAV");
        };
        for (int mel = MIN_MEL_FILTERS; mel <= MAX_MEL_FILTERS; ++mel) {
            for (int mfcc = MIN_MFCC_COUNT; mfcc <= mel; ++mfcc) {
                for (unsigned mask = 0; mask < FEATURE_MASK_COUNT; ++mask) {
                    if (!std::getline(in, line) || in.eof()) break;
                    splitTsv(line, fields);
                    ++rows;
                    if (fields.size() != width || tsvNumber<size_t>(fields[0]) != rows ||
                        tsvNumber<int>(fields[1]) != mel || tsvNumber<int>(fields[2]) != mfcc ||
                        tsvNumber<unsigned>(fields[3]) != mask || tsvNumber<size_t>(fields[5]) != tested)
                        throw fail("Неверный формат строки варианта " + std::to_string(rows));
                    const CatalogEntry entry{{mel, mfcc, mask}, tsvNumber<size_t>(fields[4]),
                        tsvNumber<double>(fields[6]), tsvNumber<double>(fields[7]),
                        tsvNumber<double>(fields[8])};
                    if (entry.correct > tested || entry.macro < 0 || entry.macro > 1 ||
                        entry.minimum < -2 || entry.margin > 2 || entry.minimum > entry.margin)
                        throw fail("Недопустимые метрики в строке " + std::to_string(rows));

                    perfect += entry.correct == tested;
                    correctSum += entry.correct;
                    ++report.histogram[entry.correct];
                    auto& heat = report.heat[mel - 1][mfcc - 1];
                    if (!heat || entry.macro > *heat) heat = entry.macro;
                    auto& maskStats = report.masks[mask];
                    if (!maskStats.count || entry.rank() > maskStats.best.rank()) maskStats.best = entry;
                    ++maskStats.count;
                    maskStats.macro += entry.macro;
                    maskStats.margin += entry.margin;

                    std::array<double, CatalogReport::correlationSize> values{};
                    values[0] = mel;
                    values[1] = mfcc;
                    values[CatalogReport::correlationSize - 4] = entry.macro;
                    values[CatalogReport::correlationSize - 3] = static_cast<double>(entry.correct) / tested;
                    values[CatalogReport::correlationSize - 2] = entry.margin;
                    values.back() = entry.minimum;
                    block[mask] = entry;
                    for (size_t bit = 0; bit < effects.size(); ++bit) {
                        const unsigned flag = 1u << bit;
                        if (!(mask & flag)) continue;
                        values[bit + 2] = 1;
                        const auto& off = block[mask ^ flag];
                        auto& effect = effects[bit];
                        ++effect.pairs;
                        effect.macro += entry.macro - off.macro;
                        effect.micro += (static_cast<double>(entry.correct) - off.correct) / tested;
                        effect.margin += entry.margin - off.margin;
                        effect.minimum += entry.minimum - off.minimum;
                    }
                    for (size_t i = 0; i < values.size(); ++i) {
                        report.sums[i] += values[i];
                        for (size_t j = 0; j <= i; ++j) report.products[i][j] += values[i] * values[j];
                    }
                    if (mel == DEFAULT_MEL_FILTERS && mfcc == DEFAULT_MFCC_COUNT &&
                        (mask == 0 || mask == FEATURE_MASK_COUNT - 1)) {
                        controls.push_back(entry);
                        if (mask) readDetails(entry, report.baselineDetails);
                    }
                    const auto position = std::upper_bound(top.begin(), top.end(), entry,
                        [](const CatalogEntry& a, const CatalogEntry& b) { return a.rank() > b.rank(); });
                    if (position == top.begin()) {
                        readDetails(entry, report.bestDetails);
                        std::fill(bestHits.begin(), bestHits.end(), 0);
                        for (size_t i = 0; i < tested; ++i)
                            if (report.bestDetails[i].first == expected[i]) ++bestHits[expected[i] - 1];
                    }
                    if (top.size() < 30 || position != top.end()) {
                        top.insert(position, entry);
                        if (top.size() > 30) top.pop_back();
                    }
                }
                if (!in || in.eof()) break;
            }
            if (!in || in.eof()) break;
        }
        if (in.bad()) throw fail("Ошибка чтения данных");
        if (!rows) throw fail("В TSV нет ни одной завершённой строки");
        if (rows == SWEEP_COUNT && std::getline(in, line)) throw fail("В TSV есть лишние строки");
        return report;
    }

    std::string summarizeCatalog(const std::filesystem::path& path, const CatalogReport& report) {
        const auto& [rows, perfect, correctSum, weights, speakers, files, singletons, expected,
            speakerTests, bestHits, bestDetails, baselineDetails, top, controls, histogram,
            effects, masks, heat, sums, products] = report;
        const size_t tested = expected.size();
        const size_t catalogSize = tested + singletons.size();
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << "СВОДКА ПО БАЗЕ\r\n" << pathUtf8(path.filename()) << "\r\n"
            << "Говорящих: " << speakers.size() << " · проверено WAV: " << tested << '/' << catalogSize
            << " · вариантов: " << rows << '/' << SWEEP_COUNT << "\r\n"
            << "Веса: " << weightingLabel(weights == "group") << "\r\n";
        if (rows < SWEEP_COUNT) out << "Перебор неполный. Учтены только записанные варианты.\r\n";
        if (!singletons.empty()) {
            out << "Говорящие с единственной записью (только в каталоге):\r\n";
            for (const auto& item : singletons) out << "  " << item << "\r\n";
        }
        out << std::fixed << std::setprecision(2)
            << "Настроек без ошибок: " << perfect << " · в среднем верных WAV: "
            << correctSum / rows << " из " << tested << "\r\n"
            << "\r\nЛучшие настройки (сначала точность по людям)\r\n";
        const auto print = [&](const CatalogEntry& entry) {
            out << entry.setting.mel << " Mel / " << entry.setting.mfcc << " MFCC"
                << " | маска " << entry.setting.mask << " · " << maskLabel(entry.setting.mask)
                << " | верно " << entry.correct << '/' << tested
                << " | по людям " << std::setprecision(2) << 100.0 * entry.macro << '%'
                << " | отрыв " << std::showpos << std::setprecision(3) << entry.margin
                << ", минимум " << entry.minimum << std::noshowpos << "\r\n";
        };
        for (size_t i = 0; i < std::min<size_t>(10, top.size()); ++i) print(top[i]);
        if (!controls.empty()) {
            out << "\r\nБазовые настройки\r\n";
            for (const auto& entry : controls) print(entry);
        }
        out << "\r\nРезультат по говорящим для первой настройки\r\n";
        for (size_t i = 0; i < speakers.size(); ++i)
            if (speakerTests[i]) out << "  " << speakers[i] << ": " << bestHits[i] << '/' << speakerTests[i] << "\r\n";
        out << "\r\nВлияние галочек при остальных равных\r\n";
        for (size_t bit = 0; bit < effects.size(); ++bit) {
            const auto& effect = effects[bit];
            if (!effect.pairs) continue;
            out << maskLabel(1u << bit) << " | точность по людям "
                << std::showpos << std::setprecision(2) << 100.0 * effect.macro / effect.pairs
                << " п.п. | отрыв " << std::setprecision(3) << effect.margin / effect.pairs
                << std::noshowpos << " | пар " << effect.pairs << "\r\n";
        }
        return out.str();
    }

    std::string escapeHtml(std::string_view input) {
        std::string result;
        result.reserve(input.size());
        for (const char c : input) {
            switch (c) {
            case '&': result += "&amp;"; break;
            case '<': result += "&lt;"; break;
            case '>': result += "&gt;"; break;
            case '"': result += "&quot;"; break;
            case '\'': result += "&#39;"; break;
            default: result += c; break;
            }
        }
        return result;
    }

    std::optional<double> catalogCorrelation(const CatalogReport& report, size_t i, size_t j) {
        const auto covariance = [&](size_t a, size_t b) {
            return report.products[std::max(a, b)][std::min(a, b)] -
                report.sums[a] * report.sums[b] / report.rows;
        };
        const double scale = std::sqrt(std::max(0.0, covariance(i, i)) * std::max(0.0, covariance(j, j)));
        if (scale <= 1e-10) return std::nullopt;
        return std::clamp(covariance(i, j) / scale, -1.0, 1.0);
    }

    std::filesystem::path saveCatalogHtml(const std::filesystem::path& source, const CatalogReport& report) {
        const size_t tested = report.expected.size();
        const auto& best = report.top.front();
        const auto number = [](double value, int precision = 3, bool sign = false) {
            std::ostringstream text;
            text.imbue(std::locale::classic());
            if (sign) text << std::showpos;
            text << std::fixed << std::setprecision(precision) << value;
            return text.str();
        };
        const auto percent = [&](double value) { return number(100 * value, 2) + "%"; };
        auto base = source.stem();
        base += std::filesystem::u8path(" — анализ");
        auto folder = source.parent_path() / base;
        for (size_t suffix = 2; !std::filesystem::create_directory(folder); ++suffix) {
            auto next = base;
            next += " (" + std::to_string(suffix) + ")";
            folder = source.parent_path() / next;
        }
        const auto page = folder / "index.html";
        std::ofstream out(page, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.imbue(std::locale::classic());
        out << R"html(<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Сводка по базе Noise Lab</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f9;color:#182a3a;font:16px/1.5 system-ui,sans-serif}
main{max-width:1120px;padding:24px 18px 55px;margin:auto}section,header,details{background:white;border:1px solid #dbe5ed;border-radius:12px;padding:21px 24px;margin:0 0 16px}
h1,h2{margin:0 0 12px;line-height:1.2}h1{font-size:30px}h2{font-size:21px}p{margin:8px 0}
.secondary{color:#4b6172}.stats{display:flex;flex-wrap:wrap;gap:12px;margin:18px 0}.stats div{min-width:145px;background:#edf5fa;padding:9px 14px;border-radius:8px}.stats b{display:block;font-size:19px}
.note{background:#fff3dc;border-left:4px solid #a3541e;padding:9px 12px}.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:7px 10px;text-align:left;border-bottom:1px solid #dbe5ed}th{background:#edf4f8}tr:nth-child(even) td{background:#f8fafc}td:last-child{white-space:nowrap}td:first-child{overflow-wrap:anywhere}
svg{display:block;width:100%;max-width:950px;height:auto;color:#182a3a}svg text{font-family:system-ui,sans-serif;font-size:13px;fill:currentColor}summary{cursor:pointer;font-size:17px;font-weight:650}summary+div{margin-top:12px}.heat{max-width:510px}.corr th,.corr td{text-align:center}.corr td[data-tint]{background:var(--tone)}
button{font:inherit;background:#edf5fa;border:1px solid #adc6d7;color:#163b56;border-radius:6px;padding:4px 11px;cursor:pointer;margin:8px 0}
@media(max-width:600px){section,header,details{padding:15px 12px}main{padding:12px}}
</style></head><body><main><header><h1>Сводка по базе Noise Lab</h1>)html";
        out << "<p class=secondary>Исходный TSV: " << escapeHtml(pathUtf8(source.filename())) << "</p>"
            << "<div class=stats><div><b>" << report.speakers.size() << "</b>Говорящих</div><div><b>"
            << tested << '/' << tested + report.singletons.size() << "</b>Проверено WAV</div><div><b>"
            << report.rows << '/' << SWEEP_COUNT << "</b>Настроек</div><div><b>" << report.perfect
            << "</b>Без ошибок</div></div><p><strong>" << best.setting.mel << " Mel / "
            << best.setting.mfcc << " MFCC, маска " << best.setting.mask << "</strong> — "
            << escapeHtml(maskLabel(best.setting.mask)) << "</p><p>" << best.correct << '/' << tested
            << " верно, точность по людям " << percent(best.macro) << ", веса: "
            << weightingLabel(report.weights == "group") << ".</p>";
        if (report.rows < SWEEP_COUNT)
            out << "<p class=note>Перебор неполный. Графики и рейтинг построены по записанным вариантам.</p>";
        out << "</header>";

        const auto startTable = [&](std::initializer_list<std::string_view> headings, const char* css = "") {
            out << "<div class=scroll><table class=\"" << css << "\"><thead><tr>";
            for (auto heading : headings) out << "<th>" << escapeHtml(heading) << "</th>";
            out << "</tr></thead><tbody>";
        };
        const auto closeTable = [&] { out << "</tbody></table></div>"; };
        const auto row = [&](std::initializer_list<std::string> values) {
            out << "<tr>";
            for (const auto& value : values) out << "<td>" << escapeHtml(value) << "</td>";
            out << "</tr>";
        };
        const auto startSettings = [&] {
            startTable({"Mel", "MFCC", "Маска", "Галочки", "Верно", "По людям", "Средний отрыв", "Мин. отрыв"});
        };
        const auto settingRow = [&](const CatalogEntry& entry) {
            row({std::to_string(entry.setting.mel), std::to_string(entry.setting.mfcc),
                std::to_string(entry.setting.mask), maskLabel(entry.setting.mask),
                std::to_string(entry.correct) + "/" + std::to_string(tested),
                percent(entry.macro), number(entry.margin, 3, true), number(entry.minimum, 3, true)});
        };
        out << "<section><h2>Лучшие настройки</h2><p class=secondary>Сначала точность по людям, затем число верных WAV, средний и минимальный отрыв. "
            << "Отрыв — сходство ожидаемого голоса минус сходство ближайшего соперника.</p>";
        startSettings();
        for (const auto& entry : report.top) settingRow(entry);
        closeTable();
        if (!report.controls.empty()) {
            out << "<h3>Контрольные настройки</h3>";
            startSettings();
            for (const auto& entry : report.controls) settingRow(entry);
            closeTable();
        }
        out << "</section>";

        out << "<section><h2>Влияние признаков</h2><p class=secondary>Изменение точности по людям при включении одной галочки. "
            << "Mel, MFCC и остальные галочки в паре одинаковы.</p>"
            << "<svg role=img aria-label='Средний эффект признаков, процентные пункты' viewBox='0 0 660 320'>"
            << "<line x1='395' x2='395' y1='7' y2='292' stroke='#9aadb8'/>";
        double span = 0.1;
        for (const auto& effect : report.effects)
            if (effect.pairs) span = std::max(span, std::abs(100 * effect.macro / effect.pairs));
        for (size_t i = 0; i < report.effects.size(); ++i) {
            const auto& effect = report.effects[i];
            if (!effect.pairs) continue;
            const double value = 100 * effect.macro / effect.pairs;
            const double end = 395 + 185 * value / span;
            const auto y = 16 + 28 * i;
            out << "<text x='5' y='" << y + 5 << "'>" << escapeHtml(maskLabel(1u << i))
                << "</text><rect x='" << std::min<double>(395, end) << "' y='" << y - 7
                << "' width='" << std::max(1.0, std::abs(end - 395)) << "' height='14' rx='2' fill='"
                << (value >= 0 ? "#17658a" : "#b35628") << "'/><text x='" << end + (value >= 0 ? 8 : -8)
                << "' y='" << y + 5 << "' text-anchor='" << (value >= 0 ? "start" : "end")
                << "'>" << number(value, 2, true) << "</text>";
        }
        out << "<text x='395' y='312' text-anchor='middle'>Изменение, п. п.</text></svg>";
        startTable({"Галочка", "Пар", "По людям, п. п.", "По WAV, п. п.", "Средний отрыв", "Мин. отрыв"});
        for (size_t i = 0; i < report.effects.size(); ++i) {
            const auto& e = report.effects[i];
            if (e.pairs) row({maskLabel(1u << i), std::to_string(e.pairs), number(100 * e.macro / e.pairs, 2, true),
                number(100 * e.micro / e.pairs, 2, true), number(e.margin / e.pairs, 3, true),
                number(e.minimum / e.pairs, 3, true)});
        }
        closeTable();
        out << "</section>";

        const auto tint = [](double value, bool warm = false) {
            const std::array<int, 3> dark = warm ? std::array<int, 3>{181, 82, 44} : std::array<int, 3>{25, 99, 138};
            std::string rgb = "rgb(";
            for (size_t i = 0; i < dark.size(); ++i) {
                if (i) rgb += ',';
                rgb += std::to_string(static_cast<int>(std::lround(249 + value * (dark[i] - 249))));
            }
            return rgb + ')';
        };
        out << "<section><h2>Лучшие пары Mel и MFCC</h2><p class=secondary>Клетка показывает максимальную точность по людям среди проверенных масок для пары. "
            << "Более тёмный цвет соответствует большей точности. Наведи указатель на клетку, чтобы увидеть число.</p>"
            << "<svg class=heat role=img aria-label='Тепловая карта Mel и MFCC' viewBox='0 0 395 397'>"
            << "<text x='2' y='17'>Mel</text><text x='347' y='380'>MFCC</text>";
        for (size_t mel = 0; mel < report.heat.size(); ++mel) {
            for (size_t mfcc = 0; mfcc <= mel; ++mfcc) {
                const auto value = report.heat[mel][mfcc];
                if (value) out << "<rect x='" << 40 + mfcc * 10 << "' y='" << 28 + (29 - mel) * 10
                    << "' width='9.5' height='9.5' fill='" << tint(*value)
                    << "'><title>Mel " << mel + 1 << ", MFCC " << mfcc + 1 << ": "
                    << percent(*value) << "</title></rect>";
            }
        }
        for (const int label : {1, 5, 10, 15, 20, 25, 30}) {
            out << "<text x='32' y='" << 36 + (30 - label) * 10 << "' text-anchor='end'>" << label
                << "</text><text x='" << 44 + (label - 1) * 10 << "' y='349' text-anchor='middle'>" << label << "</text>";
        }
        out << "<text x='40' y='380'>0%</text><text x='316' y='380'>100%</text>";
        for (int i = 0; i < 50; ++i)
            out << "<rect x='" << 69 + i * 4.8 << "' y='367' width='5' height='14' fill='" << tint(i / 49.0) << "'/>";
        out << "</svg></section>";

        out << "<section><h2>Распределение точности</h2><p class=secondary>Сколько вариантов дали каждую долю правильно распознанных записей.</p>";
        std::array<size_t, 21> bins{};
        for (size_t i = 0; i < report.histogram.size(); ++i) bins[i * 20 / tested] += report.histogram[i];
        const auto highest = *std::max_element(bins.begin(), bins.end());
        out << "<svg role=img aria-label='Распределение точности' viewBox='0 0 650 190'>"
            << "<line x1='33' x2='633' y1='143' y2='143' stroke='#9aadb8'/>";
        for (size_t i = 0; i < bins.size(); ++i) {
            const auto x = 33 + i * 28;
            const double height = bins[i] ? std::max(1.0, 115.0 * bins[i] / highest) : 0;
            out << "<rect x='" << x << "' y='" << 143 - height << "' width='23' height='" << height
                << "' fill='#17658a'><title>" << i * 5;
            if (i < 20) out << "–&lt;" << (i + 1) * 5;
            out << "%: " << bins[i] << " настроек</title></rect>";
            if (i % 4 == 0) out << "<text x='" << x + 11 << "' y='163' text-anchor='middle'>" << i * 5 << "%</text>";
        }
        out << "</svg><p>Среднее по всем вариантам: " << number(report.correctSum / report.rows, 2)
            << " правильных WAV из " << tested << ".</p></section>";

        std::array<std::string, CatalogReport::correlationSize> labels{"Mel", "MFCC"};
        for (size_t i = 0; i < report.effects.size(); ++i) labels[2 + i] = maskLabel(1u << i);
        const size_t firstMetric = labels.size() - 4;
        labels[firstMetric] = "По людям";
        labels[firstMetric + 1] = "По WAV";
        labels[firstMetric + 2] = "Средний отрыв";
        labels[firstMetric + 3] = "Мин. отрыв";
        out << "<section><h2>Корреляции Пирсона</h2><p class=secondary>Связь настроек с результатом по сетке перебора. "
            << "Оранжевый цвет показывает отрицательную связь, синий — положительную.</p>";
        startTable({"Настройка", "По людям", "По WAV", "Средний отрыв", "Мин. отрыв"}, "corr");
        for (size_t i = 0; i < firstMetric; ++i) {
            out << "<tr><th>" << escapeHtml(labels[i]) << "</th>";
            for (size_t j = firstMetric; j < labels.size(); ++j) {
                const auto r = catalogCorrelation(report, i, j);
                if (!r) out << "<td>—</td>";
                else out << "<td data-tint style='--tone:" << tint(0.52 * std::abs(*r), *r < 0)
                    << "'>" << number(*r, 3, true) << "</td>";
            }
            out << "</tr>";
        }
        closeTable();
        out << "</section><section><h2>Результаты по говорящим</h2>";
        startTable({"Говорящий", "Верно на лучшей настройке", "Проверено WAV"});
        for (size_t i = 0; i < report.speakers.size(); ++i)
            if (report.speakerTests[i]) row({report.speakers[i], std::to_string(report.bestHits[i]),
                std::to_string(report.speakerTests[i])});
        closeTable();
        for (const auto& item : report.singletons)
            out << "<p class=secondary>Один WAV, использован только как кандидат: " << escapeHtml(item) << ".</p>";
        out << "</section><details><summary>Предсказания по каждому WAV</summary>";
        startTable({"Файл", "Ожидаемый", "Победитель", "Отрыв", "Победитель при 30 Mel / 13 MFCC и всех галочках",
            "Базовый отрыв"});
        for (size_t i = 0; i < tested; ++i) {
            const auto [winner, margin] = report.bestDetails[i];
            const bool baseline = !report.baselineDetails.empty();
            row({report.files[i], report.speakers[report.expected[i] - 1], report.speakers[winner - 1],
                number(margin, 3, true), baseline ? report.speakers[report.baselineDetails[i].first - 1] : "—",
                baseline ? number(report.baselineDetails[i].second, 3, true) : "—"});
        }
        closeTable();
        out << "</details><details><summary>Лучший результат каждой маски</summary>";
        startTable({"Маска", "Галочки", "Mel", "MFCC", "Верно", "Лучшая точность по людям", "Средняя точность по людям"});
        std::vector<const CatalogMask*> ranked;
        for (const auto& mask : report.masks)
            if (mask.count) ranked.push_back(&mask);
        std::stable_sort(ranked.begin(), ranked.end(),
            [](const CatalogMask* a, const CatalogMask* b) { return a->best.rank() > b->best.rank(); });
        for (const auto* mask : ranked) {
            const auto& entry = mask->best;
            row({std::to_string(entry.setting.mask), maskLabel(entry.setting.mask),
                std::to_string(entry.setting.mel), std::to_string(entry.setting.mfcc),
                std::to_string(entry.correct) + "/" + std::to_string(tested),
                percent(entry.macro), percent(mask->macro / mask->count)});
        }
        closeTable();
        out << R"html(</details><p class=secondary>Каждый проверяемый WAV исключён из нормировки и своего профиля. Победитель выбирается среди известных говорящих. Порог «Неизвестный» в переборе базы не применяется.</p></main>
<script>
document.querySelectorAll('table').forEach((table,i)=>{
  const b=document.createElement('button');
  b.type='button';
  b.textContent='Скачать таблицу TSV';
  table.parentNode.before(b);
  b.onclick=()=>{
    const text=Array.from(table.rows,r=>Array.from(r.cells,c=>'"'+c.textContent.replaceAll('"','""')+'"').join('\t')).join('\r\n');
    const url=URL.createObjectURL(new Blob(['\ufeff',text],{type:'text/tab-separated-values;charset=utf-8'}));
    const a=document.createElement('a');
    a.href=url;
    a.download='noiselab-table-'+(i+1)+'.tsv';
    a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
});
</script></body></html>)html";
        out.close();
        return page;
    }

} // namespace sid


#if defined(_WIN32) && !defined(NOISELAB_CORE_ONLY)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commctrl.h>
#include <shobjidl.h>
#include <shellapi.h>

#ifdef _MSC_VER
#pragma comment(lib, "Ole32.lib")
#pragma comment(lib, "Uuid.lib")
#pragma comment(lib, "Comctl32.lib")
#pragma comment(lib, "Shell32.lib")
#endif

#include <chrono>
#include <future>

namespace {
    enum : int {
        ID_ADD = 1001, ID_REMOVE, ID_NAME, ID_REFERENCE, ID_QUERY, ID_ANALYZE,
        ID_LIST, ID_MFCC, ID_COPY, ID_MEL, ID_IMPORT_FOLDER, ID_SWEEP, ID_STOP_SWEEP, ID_SUMMARY,
        ID_CATALOG_SWEEP, ID_CATALOG_SUMMARY
    };
    constexpr UINT_PTR ANALYSIS_TIMER = 1;

    struct JobResult {
        std::wstring text;
        std::filesystem::path html;
    };

    struct App {
        std::vector<sid::Recording> catalog;
        std::filesystem::path query;
        std::future<JobResult> pending;
        sid::FeatureCache cache;
        std::shared_ptr<sid::SweepProgress> sweep;
        size_t sweepFileCount = 0;
        bool closeAfterSweep = false;
        size_t completedRuns = 0;
        std::vector<HWND> inputs;
        HWND list{}, speaker{}, queryText{}, threshold{}, mfcc{}, mfccLabel{}, mel{}, melLabel{};
        HWND delta{}, delta2{}, pitch{}, pauses{}, report{}, status{};
        HWND expected{}, validate{}, stopSweep{}, balanceGroups{};
        std::array<HWND, sid::spectralLabels.size()> spectral{};
    } app;

    std::wstring widen(const std::string& value) {
        if (value.empty()) return {};
        const int size = MultiByteToWideChar(CP_UTF8, 0, value.data(),
            static_cast<int>(value.size()), nullptr, 0);
        std::wstring result(size, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, value.data(), static_cast<int>(value.size()),
            result.data(), size);
        return result;
    }

    std::string narrow(const std::wstring& value) {
        if (value.empty()) return {};
        const int size = WideCharToMultiByte(CP_UTF8, 0, value.data(),
            static_cast<int>(value.size()), nullptr, 0, nullptr, nullptr);
        std::string result(size, '\0');
        WideCharToMultiByte(CP_UTF8, 0, value.data(), static_cast<int>(value.size()),
            result.data(), size, nullptr, nullptr);
        return result;
    }

    std::wstring getText(HWND control) {
        const int size = GetWindowTextLengthW(control);
        std::wstring result(size + 1, L'\0');
        result.resize(GetWindowTextW(control, result.data(), size + 1));
        return result;
    }

    void setText(HWND control, const std::wstring& text) {
        SetWindowTextW(control, text.c_str());
    }

    void showError(HWND owner, const std::exception& error) {
        MessageBoxW(owner, widen(error.what()).c_str(), L"Noise Lab", MB_OK | MB_ICONERROR);
    }

    template<class Interface>
    struct ComRelease {
        void operator()(Interface* value) const { value->Release(); }
    };

    template<class Interface>
    using ComPtr = std::unique_ptr<Interface, ComRelease<Interface>>;

    std::filesystem::path itemPath(IShellItem* item) {
        PWSTR raw = nullptr;
        if (FAILED(item->GetDisplayName(SIGDN_FILESYSPATH, &raw))) return {};
        const std::unique_ptr<wchar_t, decltype(&CoTaskMemFree)> text(raw, CoTaskMemFree);
        return std::filesystem::path(text.get());
    }

    ComPtr<IFileOpenDialog> makeFileDialog() {
        IFileOpenDialog* rawDialog = nullptr;
        if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER,
            IID_PPV_ARGS(&rawDialog)))) {
            throw std::runtime_error("Не удалось открыть окно выбора");
        }
        return ComPtr<IFileOpenDialog>(rawDialog);
    }

    std::filesystem::path selectedPath(IFileDialog* dialog) {
        IShellItem* rawItem = nullptr;
        if (FAILED(dialog->GetResult(&rawItem))) return {};
        ComPtr<IShellItem> item(rawItem);
        return itemPath(item.get());
    }

    std::filesystem::path chooseSweepReport(HWND owner, bool dataset = false) {
        IFileSaveDialog* rawDialog = nullptr;
        if (FAILED(CoCreateInstance(CLSID_FileSaveDialog, nullptr, CLSCTX_INPROC_SERVER,
                IID_PPV_ARGS(&rawDialog))))
            throw std::runtime_error("Не удалось открыть окно сохранения отчёта");
        ComPtr<IFileSaveDialog> dialog(rawDialog);
        DWORD flags = 0;
        if (FAILED(dialog->GetOptions(&flags)) ||
            FAILED(dialog->SetOptions((flags & ~FOS_OVERWRITEPROMPT) |
                FOS_PATHMUSTEXIST | FOS_FORCEFILESYSTEM)))
            throw std::runtime_error("Не удалось настроить сохранение отчёта");
        const COMDLG_FILTERSPEC format{L"Таблица TSV", L"*.tsv"};
        dialog->SetFileTypes(1, &format);
        dialog->SetDefaultExtension(L"tsv");
        dialog->SetFileName(dataset ? L"NoiseLab4-база.tsv" : L"NoiseLab4-перебор.tsv");
        dialog->SetTitle(dataset ? L"Отчёт по всей базе или продолжение перебора" :
            L"Новый TSV или продолжение существующего перебора");
        const HRESULT shown = dialog->Show(owner);
        if (shown == HRESULT_FROM_WIN32(ERROR_CANCELLED)) return {};
        if (FAILED(shown)) throw std::runtime_error("Не удалось выбрать путь отчёта");
        auto path = selectedPath(dialog.get());
        if (path.empty() || sid::keyName(sid::pathUtf8(path.extension())) != ".tsv")
            throw std::invalid_argument("Укажите файл с расширением .tsv");
        return path;
    }

    std::filesystem::path chooseFolder(HWND owner) {
        auto dialog = makeFileDialog();
        DWORD flags = 0;
        if (FAILED(dialog->GetOptions(&flags)) ||
            FAILED(dialog->SetOptions(flags | FOS_PICKFOLDERS | FOS_PATHMUSTEXIST | FOS_FORCEFILESYSTEM))) {
            throw std::runtime_error("Не удалось настроить выбор папки");
        }
        dialog->SetTitle(L"Выберите папку «Голоса» или папку одного говорящего");
        const HRESULT shown = dialog->Show(owner);
        if (shown == HRESULT_FROM_WIN32(ERROR_CANCELLED)) return {};
        if (FAILED(shown)) throw std::runtime_error("Не удалось выбрать папку");
        const auto folder = selectedPath(dialog.get());
        if (folder.empty()) throw std::runtime_error("Не удалось получить путь к папке");
        return folder;
    }

    std::vector<std::filesystem::path> chooseFiles(HWND owner, const wchar_t* title, bool multi,
        const COMDLG_FILTERSPEC& filter) {
        auto dialog = makeFileDialog();
        DWORD flags = 0;
        dialog->GetOptions(&flags);
        flags |= FOS_FILEMUSTEXIST | FOS_PATHMUSTEXIST | FOS_FORCEFILESYSTEM;
        if (multi) flags |= FOS_ALLOWMULTISELECT;
        dialog->SetOptions(flags);
        dialog->SetFileTypes(1, &filter);
        dialog->SetTitle(title);
        const HRESULT shown = dialog->Show(owner);
        if (shown == HRESULT_FROM_WIN32(ERROR_CANCELLED)) return {};
        if (FAILED(shown)) throw std::runtime_error("Не удалось выбрать файлы");

        std::vector<std::filesystem::path> paths;
        if (!multi) {
            paths.push_back(selectedPath(dialog.get()));
        }
        else {
            IShellItemArray* rawItems = nullptr;
            if (SUCCEEDED(dialog->GetResults(&rawItems))) {
                ComPtr<IShellItemArray> items(rawItems);
                DWORD count = 0;
                items->GetCount(&count);
                for (DWORD i = 0; i < count; ++i) {
                    IShellItem* rawItem = nullptr;
                    if (SUCCEEDED(items->GetItemAt(i, &rawItem))) {
                        ComPtr<IShellItem> item(rawItem);
                        paths.push_back(itemPath(item.get()));
                    }
                }
            }
        }
        paths.erase(std::remove_if(paths.begin(), paths.end(),
            [](const auto& path) { return path.empty(); }), paths.end());
        return paths;
    }

    std::vector<std::filesystem::path> chooseWavs(HWND owner, const wchar_t* title, bool multi) {
        return chooseFiles(owner, title, multi, {L"Записи WAV", L"*.wav"});
    }

    int selectedRecording() {
        return static_cast<int>(SendMessageW(app.list, LB_GETCURSEL, 0, 0));
    }

    void refreshCatalog(int selection = LB_ERR) {
        SendMessageW(app.list, LB_RESETCONTENT, 0, 0);
        for (const auto& recording : app.catalog) {
            auto line = widen(recording.speaker) + L"  ·  " + recording.path.filename().wstring();
            if (recording.isReference) line += L"  [эталон]";
            SendMessageW(app.list, LB_ADDSTRING, 0, reinterpret_cast<LPARAM>(line.c_str()));
        }
        SendMessageW(app.list, LB_SETCURSEL, selection, 0);
        setText(app.speaker, selection == LB_ERR ? L"" : widen(app.catalog[selection].speaker));
    }

    void addRecordings(HWND window) {
        const auto paths = chooseWavs(window, L"Записи известных говорящих", true);
        if (paths.empty()) return;
        int selection = selectedRecording();
        for (const auto& path : paths) {
            if (sid::findRecording(app.catalog, path) == app.catalog.end()) {
                if (selection == LB_ERR) selection = static_cast<int>(app.catalog.size());
                app.catalog.push_back({path, narrow(path.stem().wstring()), false, {}});
            }
        }
        refreshCatalog(selection);
    }

    void addFolder(HWND window) {
        const auto folder = chooseFolder(window);
        if (folder.empty()) return;
        const auto result = sid::importFolder(app.catalog, folder);
        const int selection = result.firstChanged ?
            static_cast<int>(*result.firstChanged) : selectedRecording();
        refreshCatalog(selection);
        setText(app.status, L"Добавлено " + std::to_wstring(result.added) +
            L" · имена обновлены у " + std::to_wstring(result.renamed) +
            L" · уже в каталоге " + std::to_wstring(result.unchanged));
    }

    void updateRecording(bool setReference) {
        const int selection = selectedRecording();
        if (selection == LB_ERR) throw std::runtime_error("Выберите запись в каталоге");
        auto& recording = app.catalog[selection];
        if (!setReference) {
            const auto text = getText(app.speaker);
            const auto first = text.find_first_not_of(L" \t");
            if (first == std::wstring::npos) throw std::runtime_error("Введите имя говорящего");
            recording.speaker = narrow(text.substr(first, text.find_last_not_of(L" \t") - first + 1));
        }
        else {
            recording.isReference = !recording.isReference;
        }
        if (recording.isReference) {
            const auto key = sid::keyName(recording.speaker);
            for (auto& other : app.catalog) {
                if (&other != &recording && sid::keyName(other.speaker) == key)
                    other.isReference = false;
            }
        }
        refreshCatalog(selection);
    }

    bool checked(HWND control) {
        return SendMessageW(control, BM_GETCHECK, 0, 0) == BST_CHECKED;
    }

    int sliderPosition(HWND slider) {
        return static_cast<int>(SendMessageW(slider, TBM_GETPOS, 0, 0));
    }

    void updateFeatureSliders(HWND changed) {
        int mfcc = sliderPosition(app.mfcc);
        int mel = sliderPosition(app.mel);
        if (mfcc > mel) {
            if (changed == app.mfcc) {
                mel = mfcc;
                SendMessageW(app.mel, TBM_SETPOS, TRUE, mel);
            }
            else {
                mfcc = mel;
                SendMessageW(app.mfcc, TBM_SETPOS, TRUE, mfcc);
            }
        }
        setText(app.mfccLabel, std::to_wstring(mfcc) + L" MFCC");
        setText(app.melLabel, std::to_wstring(mel) + L" Mel");
    }

    sid::ExperimentOptions readOptions() {
        sid::ExperimentOptions options;
        auto& features = options.features;
        features.mfccCount = sliderPosition(app.mfcc);
        features.melFilters = sliderPosition(app.mel);
        features.delta = checked(app.delta);
        features.delta2 = checked(app.delta2);
        features.pitch = checked(app.pitch);
        features.pauses = checked(app.pauses);
        features.balanceGroups = checked(app.balanceGroups);
        std::transform(app.spectral.begin(), app.spectral.end(), features.spectral.begin(), checked);
        options.validate = checked(app.validate);

        auto text = getText(app.threshold);
        const auto last = text.find_last_not_of(L" \t");
        if (last != std::wstring::npos) {
            text.resize(last + 1);
            std::replace(text.begin(), text.end(), L',', L'.');
            try {
                size_t parsed = 0;
                options.threshold = std::stod(text, &parsed);
                if (parsed != text.size() || !std::isfinite(options.threshold) ||
                    options.threshold < 0.0 || options.threshold > 1.0)
                    throw std::invalid_argument("threshold");
            }
            catch (const std::exception&) {
                throw std::invalid_argument("Введите порог от 0 до 1, например 0,20");
            }
        }
        return options;
    }

    std::wstring makeReport(size_t run, const std::vector<sid::Recording>& catalog,
        const std::filesystem::path& query, const sid::ExperimentOptions& options) {
        const auto result = sid::analyze(catalog, query, options, app.cache);
        const auto& features = options.features;
        const auto& classification = result.classification;
        const auto state = [](bool enabled) { return enabled ? L"вкл." : L"выкл."; };

        std::wostringstream out;
        out << std::fixed << L"Запуск " << run << L"  ·  " << query.filename().wstring() << L"\r\n"
            << L"Каталог: " << catalog.size() << L" WAV, " << result.speakers << L" говорящих"
            << L"  |  Длительность: " << std::setprecision(2) << result.query.durationSec << L" с"
            << L"  |  Активных кадров: " << result.query.activeFrames << L"\r\n"
            << L"MFCC: " << features.mfccCount << L"  |  Mel-фильтры: " << features.melFilters
            << L"  |  Порог: " << std::setprecision(3) << options.threshold
            << L"  |  Веса: " << widen(sid::weightingLabel(features.balanceGroups)) << L"\r\n"
            << L"Δ MFCC: " << state(features.delta) << L"  |  Δ² MFCC: " << state(features.delta2)
            << L"  |  F0: " << state(features.pitch) << L"  |  Тихие кадры (RMS): " << state(features.pauses) << L"\r\n";
        for (size_t i = 0; i < sid::spectralLabels.size(); ++i) {
            if (i && i % 3) out << L"  |  ";
            out << sid::spectralLabels[i] << L": " << state(features.spectral[i]);
            if (i % 3 == 2) out << L"\r\n";
        }
        if (features.pitch && result.query.meanF0 > 0.0) {
            out << L"Средняя F0: " << std::setprecision(1) << result.query.meanF0
                << L" Гц  |  Озвученные кадры: " << 100.0 * result.query.voicedRatio << L"%\r\n";
        }

        out << L"\r\nРешение: " << (classification.isUnknown ?
            L"неизвестный" : widen(classification.bestName))
            << L"  |  Лучшее сходство: " << std::setprecision(3) << classification.bestSimilarity
            << L"\r\nСоответствие (эвристическая оценка)    |    Косинусное сходство\r\n";
        for (const auto& person : classification.people) {
            out << L"  " << widen(person.name) << L" — " << std::setprecision(1)
                << person.probability << L"%    |    " << std::setprecision(3) << person.similarity << L"\r\n";
        }
        out << L"  Неизвестный — " << std::setprecision(1) << classification.unknownProbability << L"%\r\n";

        out << L"\r\nТочность на отложенных WAV каталога: ";
        if (!options.validate) {
            out << L"проверка выключена";
        }
        else if (result.validation.tested) {
            out << result.validation.correct << L"/" << result.validation.tested << L" ("
                << std::setprecision(1) << 100.0 * result.validation.correct /
                    result.validation.tested << L"%)";
        }
        else {
            out << L"нужны повторные записи говорящих";
        }
        out << L"\r\n";
        return out.str();
    }

    void setRunning(bool running) {
        for (HWND input : app.inputs) EnableWindow(input, !running);
        EnableWindow(app.stopSweep, running && app.sweep != nullptr);
        setText(app.status, running ? L"Сравнение записей…" : L"Готово");
    }

    void startAnalysis(HWND window) {
        if (app.query.empty()) throw std::invalid_argument("Выберите WAV для проверки");
        auto options = readOptions();
        if (!SetTimer(window, ANALYSIS_TIMER, 75, nullptr))
            throw std::runtime_error("Не удалось запустить анализ");
        try {
            app.pending = std::async(std::launch::async, [run = app.completedRuns + 1,
                catalog = app.catalog, query = app.query, options = std::move(options)]() mutable {
                return JobResult{makeReport(run, std::move(catalog), query, std::move(options)), {}};
            });
        }
        catch (...) {
            KillTimer(window, ANALYSIS_TIMER);
            throw;
        }
        setRunning(true);
    }

    struct SweepLockCloser {
        void operator()(void* handle) const { CloseHandle(handle); }
    };

    std::string expectedName() {
        const auto text = getText(app.expected);
        const auto first = text.find_first_not_of(L" \t");
        if (first == std::wstring::npos) return {};
        return narrow(text.substr(first, text.find_last_not_of(L" \t") - first + 1));
    }

    template<class Run>
    void startSweepJob(HWND window, const std::filesystem::path& target, size_t files, Run run) {
        if (!SetTimer(window, ANALYSIS_TIMER, 75, nullptr))
            throw std::runtime_error("Не удалось запустить перебор");
        try {
            app.sweep = std::make_shared<sid::SweepProgress>();
            app.sweepFileCount = files;
            app.pending = std::async(std::launch::async, [target, progress = app.sweep,
                run = std::move(run)]() mutable {
                auto lockPath = target;
                lockPath += L".noiselab-lock";
                HANDLE rawLock = CreateFileW(lockPath.c_str(), GENERIC_WRITE | DELETE, 0, nullptr,
                    CREATE_NEW, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
                if (rawLock == INVALID_HANDLE_VALUE)
                    throw std::runtime_error("Не удалось заблокировать TSV. Возможно, он уже открыт другим перебором");
                const std::unique_ptr<void, SweepLockCloser> lock(rawLock);
                const size_t saved = run(target, *progress);
                std::wstring text = saved == sid::SWEEP_COUNT ? L"Полный перебор завершён" :
                    L"Перебор остановлен. Выберите тот же TSV, чтобы продолжить";
                return JobResult{text + L"\r\nСохранено вариантов: " + std::to_wstring(saved) +
                    L" из " + std::to_wstring(sid::SWEEP_COUNT) + L"\r\n" + target.wstring() + L"\r\n", {}};
            });
        }
        catch (...) {
            app.sweep.reset();
            KillTimer(window, ANALYSIS_TIMER);
            throw;
        }
        setRunning(true);
        setText(app.status, L"Подготовка перебора…");
    }

    void startSweep(HWND window) {
        if (app.query.empty()) throw std::invalid_argument("Выберите WAV для проверки");
        sid::validateCatalog(app.catalog, app.query);
        const auto expectedUtf8 = expectedName();
        if (!expectedUtf8.empty() && !sid::speakerNames(app.catalog).count(sid::keyName(expectedUtf8)))
            throw std::invalid_argument("Ожидаемое имя должно совпадать с именем в каталоге");
        const auto target = chooseSweepReport(window);
        if (target.empty()) return;
        const bool balanceGroups = checked(app.balanceGroups);
        startSweepJob(window, target, app.catalog.size() + 1,
            [catalog = app.catalog, query = app.query, expectedUtf8, balanceGroups](const auto& path, auto& progress) mutable {
                return sid::runSweep(std::move(catalog), query, path, expectedUtf8, app.cache, progress, balanceGroups);
            });
    }

    void startCatalogSweep(HWND window) {
        sid::catalogFolds(app.catalog, sid::speakerNames(app.catalog));
        const auto target = chooseSweepReport(window, true);
        if (target.empty()) return;
        const bool balanceGroups = checked(app.balanceGroups);
        startSweepJob(window, target, app.catalog.size(),
            [catalog = app.catalog, balanceGroups](const auto& path, auto& progress) mutable {
                return sid::runCatalogSweep(std::move(catalog), path, app.cache, progress, balanceGroups);
            });
    }

    void startSummary(HWND window, bool catalog) {
        auto files = chooseFiles(window, catalog ? L"Выберите TSV от кнопки «Перебор базы…»" :
            L"Выберите TSV от кнопки «Перебрать все…»", !catalog, {L"Таблицы TSV", L"*.tsv"});
        if (files.empty()) return;
        if (!SetTimer(window, ANALYSIS_TIMER, 75, nullptr))
            throw std::runtime_error("Не удалось запустить обработку TSV");
        try {
            const auto fallback = catalog ? std::string{} : expectedName();
            app.pending = std::async(std::launch::async, [files = std::move(files), catalog, fallback] {
                if (!catalog) return JobResult{widen(sid::summarizeSweeps(files, fallback)), {}};
                const auto& input = files.front();
                const auto report = sid::readCatalogReport(input);
                auto text = widen(sid::summarizeCatalog(input, report));
                try {
                    auto html = sid::saveCatalogHtml(input, report);
                    return JobResult{L"HTML-отчёт: " + html.wstring() + L"\r\n\r\n" + text, std::move(html)};
                }
                catch (const std::exception&) {
                    return JobResult{L"Не удалось сохранить HTML рядом с TSV. "
                        L"Проверьте доступ на запись в эту папку.\r\n\r\n" + text, {}};
                }
            });
        }
        catch (...) {
            KillTimer(window, ANALYSIS_TIMER);
            throw;
        }
        setRunning(true);
        setText(app.status, L"Чтение TSV…");
    }

    void stopSweep() {
        if (!app.sweep) return;
        app.sweep->stop.store(true, std::memory_order_relaxed);
        EnableWindow(app.stopSweep, FALSE);
        setText(app.status, L"Остановка и сохранение…");
    }

    void finishAnalysis(HWND window) {
        if (!app.pending.valid()) return;
        if (app.pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            if (app.sweep && !app.sweep->stop.load(std::memory_order_relaxed)) {
                const auto files = app.sweep->files.load(std::memory_order_relaxed);
                const auto total = app.sweepFileCount;
                if (files < total) {
                    setText(app.status, L"Подготовка WAV: " + std::to_wstring(files) +
                        L"/" + std::to_wstring(total));
                }
                else {
                    setText(app.status, L"Вариантов: " +
                        std::to_wstring(app.sweep->rows.load(std::memory_order_relaxed)) +
                        L"/" + std::to_wstring(sid::SWEEP_COUNT));
                }
            }
            return;
        }
        KillTimer(window, ANALYSIS_TIMER);
        app.sweep.reset();
        setRunning(false);
        try {
            auto [text, html] = app.pending.get();
            if (!html.empty()) {
                const auto opened = reinterpret_cast<INT_PTR>(
                    ShellExecuteW(window, L"open", html.c_str(), nullptr, nullptr, SW_SHOWNORMAL));
                if (opened <= 32) text.insert(0, L"Откройте сохранённый HTML вручную.\r\n");
            }
            if (app.completedRuns) text.insert(0, L"\r\n────────────────────────────────\r\n\r\n");
            const int end = GetWindowTextLengthW(app.report);
            SendMessageW(app.report, EM_SETSEL, end, end);
            SendMessageW(app.report, EM_SETREADONLY, FALSE, 0);
            SendMessageW(app.report, EM_REPLACESEL, FALSE, reinterpret_cast<LPARAM>(text.c_str()));
            SendMessageW(app.report, EM_SETREADONLY, TRUE, 0);
            SendMessageW(app.report, EM_SETSEL, end, end);
            SendMessageW(app.report, EM_SCROLLCARET, 0, 0);
            ++app.completedRuns;
        }
        catch (const std::exception& error) {
            setText(app.status, L"Ошибка анализа");
            showError(window, error);
        }
        if (app.closeAfterSweep) DestroyWindow(window);
    }

    void createControls(HWND window) {
        const auto font = GetStockObject(DEFAULT_GUI_FONT);
        auto control = [&](const wchar_t* cls, const wchar_t* label, DWORD style,
            int x, int y, int w, int h, int id = 0, DWORD ex = 0, bool input = false) {
            HWND child = CreateWindowExW(ex, cls, label, WS_CHILD | WS_VISIBLE | style,
                x, y, w, h, window, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                GetModuleHandleW(nullptr), nullptr);
            SendMessageW(child, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
            if (input) app.inputs.push_back(child);
            return child;
        };
        auto label = [&](const wchar_t* text, int x, int y, int w) {
            return control(L"STATIC", text, 0, x, y, w, 20);
        };
        auto button = [&](const wchar_t* text, int x, int y, int w, int id) {
            return control(L"BUTTON", text, WS_TABSTOP | BS_PUSHBUTTON, x, y, w, 25, id, 0, true);
        };
        auto edit = [&](const wchar_t* text, int x, int y, int w, bool readOnly) {
            return control(L"EDIT", text, WS_TABSTOP | ES_AUTOHSCROLL | (readOnly ? ES_READONLY : 0),
                x, y, w, 24, 0, WS_EX_CLIENTEDGE, !readOnly);
        };
        auto check = [&](const wchar_t* text, int x, int y, int w, bool initial, int id = 0) {
            HWND child = control(L"BUTTON", text, WS_TABSTOP | BS_AUTOCHECKBOX,
                x, y, w, 20, id, 0, true);
            SendMessageW(child, BM_SETCHECK, initial ? BST_CHECKED : BST_UNCHECKED, 0);
            return child;
        };
        auto slider = [&](int y, int id, int minimum, int maximum, int initial) {
            HWND child = control(TRACKBAR_CLASSW, L"", WS_TABSTOP | TBS_AUTOTICKS,
                194, y, 246, 30, id, 0, true);
            SendMessageW(child, TBM_SETRANGE, TRUE, MAKELPARAM(minimum, maximum));
            SendMessageW(child, TBM_SETTICFREQ, 5, 0);
            SendMessageW(child, TBM_SETPOS, TRUE, initial);
            return child;
        };

        label(L"Каталог известных говорящих", 16, 12, 250);
        button(L"Добавить WAV…", 16, 35, 132, ID_ADD);
        button(L"Импорт папки…", 156, 35, 132, ID_IMPORT_FOLDER);
        button(L"Удалить запись", 296, 35, 124, ID_REMOVE);
        button(L"Установить / снять эталон", 428, 35, 170, ID_REFERENCE);
        app.list = control(L"LISTBOX", L"", WS_TABSTOP | WS_VSCROLL | LBS_NOTIFY | LBS_NOINTEGRALHEIGHT,
            16, 66, 875, 80, ID_LIST, WS_EX_CLIENTEDGE, true);
        label(L"Имя говорящего", 16, 155, 130);
        app.speaker = edit(L"", 142, 152, 240, false);
        button(L"Назначить имя", 390, 151, 132, ID_NAME);
        label(L"Общее имя объединяет записи одного человека", 534, 155, 342);

        button(L"WAV для проверки…", 16, 188, 160, ID_QUERY);
        app.queryText = edit(L"", 184, 189, 707, true);

        label(L"Признаки голоса", 16, 228, 144);
        app.balanceGroups = check(L"Баланс групп признаков", 650, 224, 240, false);
        label(L"Коэффициенты MFCC (1–30)", 16, 255, 176);
        app.mfcc = slider(249, ID_MFCC, sid::MIN_MFCC_COUNT, sid::MAX_MFCC_COUNT, sid::DEFAULT_MFCC_COUNT);
        app.mfccLabel = label(L"", 450, 255, 125);
        label(L"Порог сходства (0–1)", 650, 255, 146);
        app.threshold = edit(L"0,20", 799, 252, 92, false);

        label(L"Mel-фильтры (1–30)", 16, 286, 176);
        app.mel = slider(280, ID_MEL, sid::MIN_MEL_FILTERS, sid::MAX_MEL_FILTERS, sid::DEFAULT_MEL_FILTERS);
        app.melLabel = label(L"", 450, 286, 125);
        updateFeatureSliders(app.mfcc);
        label(L"Ожидаемое имя", 574, 286, 167);
        app.expected = edit(L"", 745, 281, 146, false);

        app.delta = check(L"Δ MFCC", 16, 316, 125, true);
        app.delta2 = check(L"Δ² MFCC", 166, 316, 130, true);
        app.pitch = check(L"Основная частота F0", 316, 316, 175, true);
        app.pauses = check(L"Тихие кадры (RMS)", 506, 316, 140, true);
        app.validate = check(L"Проверка каталога", 650, 316, 240, true);

        for (size_t i = 0; i < sid::spectralLabels.size(); ++i) {
            const int x = 16 + 225 * static_cast<int>(i % 3);
            const int y = 344 + 24 * static_cast<int>(i / 3);
            app.spectral[i] = check(sid::spectralLabels[i], x, y, 214, true);
        }

        button(L"Сравнить", 16, 402, 97, ID_ANALYZE);
        button(L"Копировать отчёт", 119, 402, 115, ID_COPY);
        button(L"Перебрать все…", 240, 402, 111, ID_SWEEP);
        app.stopSweep = button(L"Остановить", 357, 402, 90, ID_STOP_SWEEP);
        EnableWindow(app.stopSweep, FALSE);
        button(L"Сводка по WAV…", 453, 402, 120, ID_SUMMARY);
        button(L"Перебор базы…", 579, 402, 126, ID_CATALOG_SWEEP);
        button(L"Сводка по базе…", 711, 402, 150, ID_CATALOG_SUMMARY);
        app.status = label(L"Готово", 691, 369, 200);
        app.report = control(L"EDIT", L"", WS_TABSTOP | WS_VSCROLL | ES_MULTILINE |
            ES_READONLY | ES_AUTOVSCROLL, 16, 437, 875, 180, 0, WS_EX_CLIENTEDGE);
        SendMessageW(app.report, EM_SETLIMITTEXT, 0, 0);
    }

    LRESULT CALLBACK windowProc(HWND window, UINT message, WPARAM wParam, LPARAM lParam) {
        switch (message) {
        case WM_CREATE:
            createControls(window);
            return 0;
        case WM_GETMINMAXINFO: {
            auto* limits = reinterpret_cast<MINMAXINFO*>(lParam);
            limits->ptMinTrackSize = {930, 640};
            return 0;
        }
        case WM_SIZE: {
            const int width = LOWORD(lParam) - 32;
            const int height = HIWORD(lParam);
            if (app.list) MoveWindow(app.list, 16, 66, width, 80, TRUE);
            if (app.queryText) MoveWindow(app.queryText, 184, 189, width - 168, 24, TRUE);
            if (app.report) MoveWindow(app.report, 16, 437, width, std::max(0, height - 453), TRUE);
            return 0;
        }
        case WM_HSCROLL: {
            HWND changed = reinterpret_cast<HWND>(lParam);
            if (changed == app.mfcc || changed == app.mel) updateFeatureSliders(changed);
            return 0;
        }
        case WM_TIMER:
            if (wParam == ANALYSIS_TIMER) finishAnalysis(window);
            return 0;
        case WM_CLOSE:
            if (app.sweep) {
                app.closeAfterSweep = true;
                stopSweep();
                return 0;
            }
            if (app.pending.valid()) return 0;
            break;
        case WM_COMMAND:
            if (LOWORD(wParam) == ID_STOP_SWEEP) {
                stopSweep();
                return 0;
            }
            if (app.pending.valid()) return 0;
            try {
                switch (LOWORD(wParam)) {
                case ID_ADD: addRecordings(window); break;
                case ID_IMPORT_FOLDER: addFolder(window); break;
                case ID_REMOVE:
                    if (const int selected = selectedRecording(); selected != LB_ERR) {
                        app.catalog.erase(app.catalog.begin() + selected);
                        const int last = static_cast<int>(app.catalog.size()) - 1;
                        refreshCatalog(std::min(selected, last));
                    }
                    break;
                case ID_NAME: updateRecording(false); break;
                case ID_REFERENCE: updateRecording(true); break;
                case ID_QUERY:
                    if (auto files = chooseWavs(window, L"Запись для проверки", false); !files.empty()) {
                        app.query = files.front();
                        setText(app.queryText, app.query.wstring());
                    }
                    break;
                case ID_ANALYZE: startAnalysis(window); break;
                case ID_SWEEP: startSweep(window); break;
                case ID_CATALOG_SWEEP: startCatalogSweep(window); break;
                case ID_SUMMARY: startSummary(window, false); break;
                case ID_CATALOG_SUMMARY: startSummary(window, true); break;
                case ID_COPY:
                    if (app.completedRuns) {
                        DWORD first = 0, last = 0;
                        SendMessageW(app.report, EM_GETSEL, reinterpret_cast<WPARAM>(&first),
                            reinterpret_cast<LPARAM>(&last));
                        SendMessageW(app.report, EM_SETSEL, 0, -1);
                        SendMessageW(app.report, WM_COPY, 0, 0);
                        SendMessageW(app.report, EM_SETSEL, first, last);
                        setText(app.status, L"Отчёт скопирован");
                    }
                    break;
                case ID_LIST:
                    if (HIWORD(wParam) == LBN_SELCHANGE && selectedRecording() != LB_ERR)
                        setText(app.speaker, widen(app.catalog[selectedRecording()].speaker));
                    break;
                }
            }
            catch (const std::exception& error) {
                showError(window, error);
            }
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
        }
        return DefWindowProcW(window, message, wParam, lParam);
    }
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    const HRESULT initialized = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    INITCOMMONCONTROLSEX controls{sizeof(controls), ICC_BAR_CLASSES};
    InitCommonControlsEx(&controls);
    const wchar_t className[] = L"NoiseLabSpeakerComparison";
    WNDCLASSW wc{};
    wc.lpfnWndProc = windowProc;
    wc.hInstance = instance;
    wc.lpszClassName = className;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    wc.hbrBackground = GetSysColorBrush(COLOR_BTNFACE);
    RegisterClassW(&wc);
    HWND window = CreateWindowExW(WS_EX_CONTROLPARENT, className,
        L"Noise Lab 4 — распознавание говорящего", WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT, 950, 710, nullptr, nullptr, instance, nullptr);
    if (!window) {
        if (SUCCEEDED(initialized)) CoUninitialize();
        return 1;
    }

    ShowWindow(window, show);
    MSG message{};
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        if (!IsDialogMessageW(window, &message)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
    if (SUCCEEDED(initialized)) CoUninitialize();
    return static_cast<int>(message.wParam);
}

#endif

