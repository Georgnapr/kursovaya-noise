#include <iostream>
#include <random>

#define NOISELAB_CORE_ONLY
#include "Identifier.cpp"

namespace {
    void expect(bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    }

    std::vector<double> tone(double hz, double phase, double secondHarmonic = 0.0,
        int sampleRate = sid::TARGET_SR, size_t length = 8000) {
        std::vector<double> signal(length);
        for (size_t i = 0; i < signal.size(); ++i) {
            const double angle = 2.0 * sid::PI * hz * i / sampleRate + phase;
            signal[i] = 0.1 * (std::sin(angle) + secondHarmonic * std::sin(2 * angle));
        }
        return signal;
    }

    void testPitch() {
        const auto track = [](const std::vector<double>& x) {
            return sid::estimatePitch(x, 1 + (x.size() - sid::FRAME_SIZE) / sid::HOP_SIZE);
        };
        const auto inTune = [&](const std::vector<double>& signal, double hz, double tolerance) {
            const auto estimated = track(signal);
            expect(std::count_if(estimated.begin(), estimated.end(),
                [&](double f) { return std::abs(f - hz) < tolerance; }) >= estimated.size() * 0.8,
                "Pitch should be in tune on most frames");
        };
        for (double hz : {65.0, 70.0, 80.0, 100.0, 150.0, 200.0, 300.0, 440.0, 450.0})
            for (double phase : {0.0, 0.5 * sid::PI, sid::PI, 1.5 * sid::PI}) {
                inTune(tone(hz, phase), hz, 1.0);
                inTune(tone(hz, phase, 1.0), hz, 1.0);
            }
        inTune(tone(100.0, 0.3, 8.0), 100.0, 1.0);

        const auto noPitch = [&](const std::vector<double>& signal) {
            const auto estimated = track(signal);
            expect(std::none_of(estimated.begin(), estimated.end(), [](double f) { return f > 0.0; }),
                "Unexpected voiced frame");
        };
        for (double hz : {50.0, 550.0, 800.0}) noPitch(tone(hz, 0.1));
        noPitch(std::vector<double>(8000, 0.3));

        std::mt19937 engine(42);
        std::normal_distribution<double> noise(0.0, 0.007);
        auto noisyTone = tone(80.0, 0.3, 1.0);
        for (double& value : noisyTone) value += noise(engine);
        inTune(noisyTone, 80.0, 2.0);
        std::vector<double> white(16000);
        for (double& value : white) value = noise(engine);
        noPitch(white);
    }

    void testResampling() {
        const auto gain = [](int rate, double hz) {
            const auto input = tone(hz, 0.3, 0.0, rate, rate);
            const auto output = sid::resample(input, rate, sid::TARGET_SR);
            expect(output.size() == sid::TARGET_SR, "Resampling must preserve duration");
            auto start = output.begin() + 160, end = output.end() - 160;
            return std::sqrt(2.0 * std::inner_product(start, end, start, 0.0) / (end - start)) / 0.1;
        };
        for (int rate : {22050, 44100, 47999, 48000, 96000, 192000, 384000}) {
            expect(std::abs(gain(rate, 1000.0) - 1.0) < 0.001, "Resampling reduced low-frequency gain");
            expect(std::abs(gain(rate, 7000.0) - 1.0) < 0.001, "Resampling reduced 7 kHz gain");
            for (double hz : {8100.0, 8500.0, 9000.0, 10000.0})
                expect(gain(rate, hz) < 0.00018, "Insufficient rejection above the new Nyquist frequency");
        }
        const auto constant = sid::resample(std::vector<double>(8000, 0.125), 8000, sid::TARGET_SR);
        expect(constant.size() == sid::TARGET_SR, "Upsampling must preserve duration");
        for (double sample : constant)
            expect(std::abs(sample - 0.125) < 1e-13, "Resampling changed DC at a phase or boundary");
    }

    void testDeltas() {
        std::vector<sid::Frame> frames(17);
        for (size_t i = 0; i < frames.size(); ++i) {
            frames[i].active = i != 4;
            frames[i].mfcc[0] = i < 4 ? 3.0 : 2.0 * i;
            if (!frames[i].active) frames[i].mfcc[0] = 0.0;
        }
        const auto first = sid::derivative(frames, 1, [](const auto& frame) -> const auto& { return frame.mfcc; });
        for (size_t i = 0; i < frames.size(); ++i) frames[i].delta = first[i];
        const auto second = sid::derivative(frames, 1, [](const auto& frame) -> const auto& { return frame.delta; });
        expect(first[3][0] == 0.0 && second[3][0] == 0.0, "Delta crossed a quiet gap");
        expect(first[4][0] == 0.0, "Inactive frame has a delta");
        expect(first[10][0] == 2.0 && second[10][0] == 0.0, "Incorrect delta of a linear ramp");
    }

    void testSpectralFeatures() {
        expect(sid::spectralFlatness({123.0, 1.0, 1.0}) == 1.0, "Flat spectrum must have unit flatness");
        expect(std::abs(sid::spectralFlatness({0.0, 1.0, 0.0}) - 2e-9) < 1e-20,
            "Flatness must include the same bins in both means");
        expect(sid::spectralFlux({0.6, 0.8}, {0.6, 0.8}) == 0.0, "Unchanged magnitude shape must have zero flux");
        const auto forward = sid::spectralFlux({0.0, 1.0}, {1.0, 0.0});
        expect(forward == sid::spectralFlux({1.0, 0.0}, {0.0, 1.0}), "Flux must be symmetric");
        expect(std::abs(forward - std::sqrt(2.0)) < 1e-14, "Incorrect distance between disjoint spectral shapes");
        std::vector<double> power(sid::FFT_SIZE / 2 + 1);
        power[32] = 4.0; // 1 kHz has a negative-frequency partner.
        power.back() = 1.0; // Nyquist does not.
        const auto energy = sid::spectralEnergy(power);
        expect(std::abs(energy.highRatio - 1.0 / 9.0) < 1e-14, "Incorrect one-sided high-frequency energy");
        expect(std::abs(energy.centroid - 2.0 / 9.0) < 1e-14, "Incorrect one-sided power centroid");
        expect(energy.rolloff == 0.125, "Incorrect one-sided power roll-off");

        std::vector<double> signal(4800);
        const auto sinusoid = tone(200.0, 0.1, 0.0, sid::TARGET_SR, 1600);
        std::copy(sinusoid.begin(), sinusoid.end(), signal.begin());
        std::transform(sinusoid.begin(), sinusoid.end(), signal.begin() + 3200,
            [](double value) { return value * 0.5; });
        sid::FeatureOptions options;
        options.melFilters = options.mfccCount = 1;
        const auto embedding = sid::extractEmbedding(signal, options, sid::makeMelBank(options));
        expect(embedding.pauseRatio > 0.1, "The test signal must have a quiet gap");
        expect(std::isfinite(embedding.x[18]) && embedding.x[18] < 0.1, "Unexpected flux between periodic frames");
    }

    void testImputationAndWeights() {
        std::vector<sid::Recording> recs(2);
        recs[0].speaker = "A";
        recs[0].emb.x = {sid::MISSING_DESCRIPTOR, sid::MISSING_DESCRIPTOR};
        recs[1].speaker = "B";
        recs[1].emb.x = {7.0, sid::MISSING_DESCRIPTOR};
        const auto scaler = sid::fitScaler(recs, {0, 1});
        expect(scaler.mean[0] == 7.0, "Missing descriptor biased the training mean");
        const auto query = sid::standardize({sid::MISSING_DESCRIPTOR, 10.0}, scaler);
        expect(query[0] == 0.0 && query[1] == 0.0, "Missing or unlearned dimensions must be neutral");
        sid::FeatureOptions options;
        options.balanceGroups = true;
        const auto scales = sid::groupScales(options);
        expect(scales.size() == 69, "Incorrect dimension count");
        expect(std::abs(scales.front() - 1.0 / std::sqrt(26.0)) < 1e-14 && scales.back() == 1.0,
            "Incorrect group scale");
    }

    void testSweepMatchesClassifier() {
        constexpr int mel = 3, mfcc = 2;
        std::vector<sid::Recording> catalog(4);
        sid::Embedding query;
        query.x.resize(4 * mel + sid::COMMON_FEATURES);
        for (size_t j = 0; j < query.x.size(); ++j) query.x[j] = std::sin(0.7 * j + 2.0);
        for (size_t i = 0; i < catalog.size(); ++i) {
            catalog[i].speaker = i < 2 ? "A" : "B";
            catalog[i].isReference = i == 0;
            auto& features = catalog[i].emb.x;
            features.resize(query.x.size());
            for (size_t j = 0; j < features.size(); ++j) features[j] = std::sin(0.7 * j + i);
        }
        query.x[4 * mel] = sid::MISSING_DESCRIPTOR;
        catalog[0].emb.x[4 * mel + 1] = sid::MISSING_DESCRIPTOR;
        const std::vector<size_t> training{0, 1, 2, 3};
        const auto scaler = sid::fitScaler(catalog, training);
        const auto models = sid::trainModels(catalog, training, scaler, false);
        const auto standardized = sid::standardize(query.x, scaler);
        for (bool balanced : {false, true}) {
            const auto scores = sid::sweepScores(standardized, models, mel, mfcc, balanced);
            for (unsigned mask = 0; mask < sid::FEATURE_MASK_COUNT; ++mask) {
                sid::FeatureOptions options;
                options.melFilters = mel;
                options.mfccCount = mfcc;
                options.delta = (mask & 1);
                options.delta2 = (mask & 2);
                options.pitch = (mask & 4);
                options.pauses = (mask & 8);
                options.balanceGroups = balanced;
                for (size_t i = 0; i < options.spectral.size(); ++i) options.spectral[i] = (mask & (16u << i));
                auto selected = catalog;
                for (auto& sample : selected) sample.emb = sid::selectFeatures(sample.emb, options);
                const auto result = sid::classify(selected, sid::selectFeatures(query, options), -1.0,
                    sid::groupScales(options));
                for (const auto& person : result.people) {
                    const size_t speaker = person.name == "A" ? 0 : 1;
                    expect(std::abs(scores[mask * models.size() + speaker] - person.similarity) < 1e-12,
                        "A sweep score disagrees with ordinary recognition");
                }
            }
        }
    }
}

int main() {
    try {
        testPitch();
        testResampling();
        testDeltas();
        testSpectralFeatures();
        testImputationAndWeights();
        testSweepMatchesClassifier();
        std::cout << "Signal, missing-data and group-scale checks passed.\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
