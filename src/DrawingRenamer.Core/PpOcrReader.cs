using System.Text;
using System.Text.RegularExpressions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace DrawingRenamer;

// Raw is the selected CTC text before language/lookalike substitutions or punctuation cleanup.
internal readonly record struct OcrReading(string Text, double Confidence, double Score, string Raw, OcrTokenEvidence? Tokens = null)
{
    internal static OcrReading Empty => new("", 0, 0, "");
}

internal sealed class PpOcrReader(string languages, bool useGpu = false, DiagnosticLog? log = null,
    string? gpuAdapterName = null, bool officialWeights = false)
{
    private static readonly Backend EastSlavic = new("eslav");
    private static readonly Backend English = new("en");
    private static readonly Backend OfficialEastSlavic = new("eslav", official: true);
    private static readonly Backend OfficialEnglish = new("en", official: true);
    private static readonly double[] Shears = [.20, .27, .35];
    internal bool FellBackToCpu { get; private set; }
    private readonly bool russian = languages.Split('+').Contains("rus");
    internal RecoveryAlphabet Alphabet => languages == "rus+eng" ? RecoveryAlphabet.Bilingual :
        russian ? RecoveryAlphabet.Russian : RecoveryAlphabet.English;

    internal (string Text, double Confidence, double Score) Read(Raster raster, int turn, CancellationToken token,
        bool preferEnglish = false, bool isDesignation = false, bool singleLine = false)
    {
        var result = Observe(raster, turn, token, preferEnglish, isDesignation, singleLine);
        return (result.Text, result.Confidence, result.Score);
    }

    // A recovery pass runs one existing model, once per line, without the legacy shears/English retries.
    internal OcrReading Observe(Raster raster, int turn, CancellationToken token, bool preferEnglish = false,
        bool isDesignation = false, bool singleLine = false, bool recoveryPass = false,
        bool captureTokens = false, bool allowFocusSource = false, bool requireSingleBand = false)
    {
        token.ThrowIfCancellationRequested();
        var upright = raster.Orient(turn);
        var englishModel = officialWeights ? OfficialEnglish : English;
        var model = !russian || (recoveryPass && preferEnglish && languages == "rus+eng") ? englishModel
            : officialWeights ? OfficialEastSlavic : EastSlavic;
        var best = Recognize(upright, model, allowFocusSource && !singleLine);
        if (!recoveryPass && best.Confidence < .97 && best.Text.Length > 0)
        {
            // The lettering can be inclined even after the page and stamp are aligned.
            foreach (var shear in Shears)
            {
                var corrected = Recognize(upright.Orient(0, shear), model);
                // A small confidence gain alone does not justify distorting the original glyphs.
                corrected = corrected with { Score = corrected.Score - .05 };
                if (corrected.Score > best.Score) best = corrected;
            }
        }

        if (!recoveryPass && preferEnglish && languages == "rus+eng" && !best.Text.Any(IsCyrillic))
        {
            var english = Recognize(upright, englishModel, allowFocusSource && !singleLine);
            if (english.Score > best.Score) best = english;
        }

        if (Regex.IsMatch(best.Text, @"^\(\d+$")) best = best with { Text = (russian ? "С" : "C") + best.Text[1..] };
        if (russian) best = best with { Text = PreferCyrillic(best.Text) };
        return best;

        OcrReading Recognize(Raster image, Backend recognizer, bool canFocus = false)
        {
            token.ThrowIfCancellationRequested();
            var lines = FindLines(image);
            if (lines.Count == 0 || (requireSingleBand && lines.Count != 1) ||
                (recoveryPass && lines.Count > 3)) return OcrReading.Empty;

            var height = lines.Max(line => line.Bottom - line.Top);
            var inferred = lines.Where(line => line.Bottom - line.Top >= height * .35)
                .Select(line => recognizer.ReadLine(image, line, token, useGpu, gpuAdapterName, log, () => FellBackToCpu = true,
                    captureTokens, canFocus && lines.Count == 1));
            // An empty recognized line is omitted from the original joined OCR result
            // but still constitutes missing evidence for the opt-in review.
            var allReadings = captureTokens ? inferred.ToArray() : null;
            var readings = (allReadings ?? inferred).Where(line => line.Text.Length > 0).ToArray();
            if (readings.Length == 0) return OcrReading.Empty;

            var raw = string.Join(" ", readings.Select(line => line.Text));
            var text = raw;
            if (isDesignation) text = text.Trim('.', ':', ' ');
            var confidence = readings.Average(line => line.Confidence);
            var score = confidence;
            if (isDesignation && !text.Any(char.IsDigit)) score -= .12;
            return new(text, confidence, score, raw, captureTokens
                ? OcrTokenEvidence.Collect(allReadings!, canFocus && lines.Count == 1 ? image : null) : null);
        }

        List<Line> FindLines(Raster image)
        {
            using var timing = OcrPerformanceProfile.Measure("FindLines");
            var rows = new int[image.Height];
            for (var y = 0; y < image.Height; y++)
            {
                if ((y & 31) == 0) token.ThrowIfCancellationRequested();
                for (var x = 0; x < image.Width; x++)
                    if (Dark(image, x, y)) rows[y]++;
            }

            var minInk = Math.Max(2, image.Width / 140);
            var gap = Math.Clamp(image.Height / 80, 2, 6);
            var lines = new List<Line>();
            for (var top = 0; top < image.Height; top++)
            {
                if (!IsTextRow(top)) continue;
                var bottom = top;
                for (var y = top + 1; y < image.Height && (singleLine || y - bottom <= gap); y++)
                    if (IsTextRow(y)) bottom = y;
                if (bottom - top >= 2)
                {
                    var left = image.Width;
                    var right = 0;
                    for (var y = top; y <= bottom; y++)
                    {
                        if (rows[y] >= image.Width * .85) continue;
                        for (var x = 0; x < image.Width; x++)
                        {
                            if (!Dark(image, x, y)) continue;
                            left = Math.Min(left, x);
                            right = Math.Max(right, x + 1);
                        }
                    }
                    if (right > left) lines.Add(new(left, top, right, bottom + 1));
                }
                top = bottom;
            }
            return lines;

            bool IsTextRow(int y) => rows[y] >= minInk && rows[y] < image.Width * .85;
        }
    }

    private static bool Dark(Raster image, int x, int y)
    {
        var offset = (y * image.Width + x) * 4;
        return image.Pixels[offset] + image.Pixels[offset + 1] + image.Pixels[offset + 2] < 660;
    }

    private static bool IsCyrillic(char c) => c is >= '\u0400' and <= '\u052f';

    private static string PreferCyrillic(string text) => Regex.Replace(text.Replace('(', 'С'), @"[\p{L}\p{M}\d]+", match =>
    {
        const string latin = "ABCEHKMOPTXYaceopxy";
        const string cyrillic = "АВСЕНКМОРТХУасеорху";
        if (match.Value.Any(c => char.IsLetter(c) && !IsCyrillic(c) && !latin.Contains(c)))
            return match.Value;

        return string.Concat(match.Value.Select(c =>
        {
            var index = latin.IndexOf(c);
            return index >= 0 ? cyrillic[index] : c;
        }));
    });

    private readonly record struct Line(int Left, int Top, int Right, int Bottom);

    private sealed class Backend(string language, bool official = false)
    {
        private readonly Lazy<Model> cpu = new(() => new(language, null, official));
        private Model? gpu;
        private OcrGpuAdapter? adapter;
        private string? configuredName;
        private bool configured;
        private readonly object gpuGate = new();
        private string? fallback;
        private int reportedCpu;
        private bool reportedGpu;
        private bool reportedFallback;

        internal OcrLineReading ReadLine(Raster image, Line line, CancellationToken token,
            bool useGpu, string? gpuAdapterName, DiagnosticLog? log, Action onFallback, bool captureTokens, bool allowProjection)
        {
            if (useGpu)
            {
                // ONNX Runtime allows only one Run at a time per DirectML session.
                lock (gpuGate)
                {
                    token.ThrowIfCancellationRequested();
                    if (!configured || !string.Equals(configuredName, gpuAdapterName, StringComparison.OrdinalIgnoreCase))
                    {
                        gpu?.Dispose();
                        gpu = null;
                        configuredName = gpuAdapterName;
                        configured = true;
                        adapter = string.IsNullOrWhiteSpace(gpuAdapterName) ? null :
                            OcrGpuAdapters.FindUnique(OcrGpuAdapters.Enumerate(), gpuAdapterName);
                        fallback = adapter is null ? "Выбранный адаптер DXGI не указан, отсутствует или неоднозначен." : null;
                        reportedGpu = reportedFallback = false;
                    }
                    if (adapter is { } selected && fallback is null)
                    {
                        try
                        {
                            gpu ??= new Model(language, selected.DxgiIndex, official);
                            var result = gpu.ReadLine(image, line, token, captureTokens, allowProjection);
                            if (!reportedGpu && log is not null)
                            {
                                log.Info("OCR.Device", $"Model={language}; Requested=GPU; Active=DirectML; Adapter={selected.Name}; DxgiIndex={selected.DxgiIndex}");
                                reportedGpu = true;
                            }
                            return result;
                        }
                        catch (Exception ex) when (ex is OnnxRuntimeException or DllNotFoundException or
                            EntryPointNotFoundException or PlatformNotSupportedException or BadImageFormatException)
                        {
                            fallback = ex.Message;
                            gpu?.Dispose();
                            gpu = null;
                        }
                    }
                    onFallback();
                    if (!reportedFallback && log is not null)
                    {
                        log.Warning("OCR.Device", $"Model={language}; Requested=GPU; Active=CPU; Fallback={fallback}");
                        reportedFallback = true;
                    }
                }
            }
            else if (log is not null && Interlocked.Exchange(ref reportedCpu, 1) == 0)
                log.Info("OCR.Device", $"Model={language}; Requested=CPU; Active=CPU");

            return cpu.Value.ReadLine(image, line, token, captureTokens, allowProjection);
        }
    }

    private sealed class Model : IDisposable
    {
        private const int ImageHeight = 48;
        // The two shipped PP-OCRv5 recognizers produce T=W/8 for widths divisible
        // by eight. Other shapes may be decoded but must not be used to crop.
        private const int CtcInputStep = 8;
        private readonly InferenceSession session;
        private readonly string inputName;
        private readonly string[] alphabet;

        internal Model(string language, int? gpuIndex, bool official)
        {
            using var timing = OcrPerformanceProfile.Measure("SessionInit");
            using var options = new SessionOptions { IntraOpNumThreads = 2 };
            if (gpuIndex is int index)
            {
                if (!OperatingSystem.IsWindows()) throw new PlatformNotSupportedException("DirectML requires Windows.");
                options.EnableMemoryPattern = false;
                options.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
                options.AppendExecutionProvider_DML(index);
            }
            session = official ? new InferenceSession(OfficialPaddleV5.Load(language), options)
                : new InferenceSession(Path.Combine(AppContext.BaseDirectory, "ppocr", $"{language}_PP-OCRv5_rec_mobile.onnx"), options);
            inputName = session.InputNames.Single();
            var characters = session.ModelMetadata.CustomMetadataMap["character"];
            alphabet = ["", .. characters.TrimEnd('\r', '\n').Split('\n').Select(c => c.TrimEnd('\r')), " "];
        }

        public void Dispose() => session.Dispose();

        internal OcrLineReading ReadLine(Raster image, Line line, CancellationToken token, bool captureTokens, bool allowProjection)
        {
            token.ThrowIfCancellationRequested();
            DenseTensor<float> input;
            int width, resizedWidth, margin;
            double scaleX;
            using (OcrPerformanceProfile.Measure("Tensor"))
            {
                var height = line.Bottom - line.Top;
                margin = Math.Max(1, height / 6);
                var scale = (height + 2 * margin) / (double)ImageHeight;
                resizedWidth = Math.Clamp((int)Math.Ceiling((line.Right - line.Left + 2 * margin) / scale), 1, 1280);
                scaleX = Math.Max(scale, (line.Right - line.Left + 2 * margin) / (double)resizedWidth);
                width = Math.Max(320, resizedWidth);
                input = new DenseTensor<float>([1, 3, ImageHeight, width]);
                var values = input.Buffer.Span;
                var plane = width * ImageHeight;
                for (var y = 0; y < ImageHeight; y++)
                for (var x = 0; x < resizedWidth; x++)
                {
                    var sourceX = line.Left - margin + (x + .5) * scaleX - .5;
                    var sourceY = line.Top - margin + (y + .5) * scale - .5;
                    var ix = (int)Math.Floor(sourceX);
                    var iy = (int)Math.Floor(sourceY);
                    var fx = (float)(sourceX - ix);
                    var fy = (float)(sourceY - iy);
                    for (var channel = 0; channel < 3; channel++)
                    {
                        var top = Sample(ix, iy, channel) * (1 - fx) + Sample(ix + 1, iy, channel) * fx;
                        var bottom = Sample(ix, iy + 1, channel) * (1 - fx) + Sample(ix + 1, iy + 1, channel) * fx;
                        values[channel * plane + y * width + x] = (top * (1 - fy) + bottom * fy) / 127.5f - 1;
                    }
                }
            }

            if (captureTokens) token.ThrowIfCancellationRequested(); // no additional native call after budget
            IDisposableReadOnlyCollection<DisposableNamedOnnxValue> result;
            using (OcrPerformanceProfile.Measure("OnnxRun", width))
                result = session.Run([NamedOnnxValue.CreateFromTensor(inputName, input)]);
            using var output = result;
            token.ThrowIfCancellationRequested();
            using var decode = OcrPerformanceProfile.Measure("Decode");
            var probabilities = output.Single().AsTensor<float>();
            var classes = probabilities.Dimensions[2];
            if (classes != alphabet.Length) throw new InvalidDataException("PP-OCR model alphabet does not match its output.");

            var text = new StringBuilder();
            var sum = 0d;
            var count = 0;
            var previous = 0;
            var scores = probabilities.ToArray();
            for (var time = 0; time < scores.Length; time += classes)
            {
                var best = 0;
                for (var i = 1; i < classes; i++)
                    if (scores[time + i] > scores[time + best]) best = i;
                if (best != 0 && best != previous)
                {
                    text.Append(alphabet[best]);
                    sum += scores[time + best];
                    count++;
                }
                previous = best;
            }
            var raw = text.ToString().Trim();
            var confidence = count == 0 ? 0 : sum / count;
            var frames = scores.Length / classes;
            if (!captureTokens || raw.Length == 0 || probabilities.Rank != 3 || probabilities.Dimensions[0] != 1 ||
                probabilities.Dimensions[1] != frames) return new(raw, confidence);
            CtcToken[] tokens;
            using (OcrPerformanceProfile.MeasureWork("TokenEvidence"))
                tokens = CtcTokenEvidence.Analyze(scores, alphabet, token);
            // Reject mismatched observations rather than attach them to a character
            // chosen by a different path. The original CTC string/mean are unchanged.
            if (tokens.Length == 0 || !string.Equals(raw,
                string.Concat(tokens.Select(item => item.Text)).Trim(), StringComparison.Ordinal))
                return new(raw, confidence);
            var canProject = allowProjection && frames * CtcInputStep == width;
            var projection = new CtcLineProjection(canProject, image.Width, line.Left, line.Right, width, resizedWidth,
                CtcInputStep, line.Left - margin, scaleX);
            return new(raw, confidence, tokens, frames, projection, line.Top, line.Bottom);

            byte Sample(int x, int y, int channel) => x >= 0 && x < image.Width &&
                y >= 0 && y < image.Height ? image.Pixels[(y * image.Width + x) * 4 + channel] : (byte)255;
        }
    }
}
