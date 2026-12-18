using System.Diagnostics;

namespace DrawingRenamer;

internal enum RecoveryAlphabet { English, Russian, Bilingual }
internal enum RecoveryDecision { Retained, Conflict, Recovered, TokenUncertain }
internal readonly record struct RecoveryResult(OcrReading Reading, RecoveryDecision Decision);

// One instance per document/manual selection. No static cache of images or document text.
internal sealed class AdaptiveFieldRecovery(DiagnosticLog? log, bool fadedRecovery = true, bool reviewTokens = false)
{
    internal const int MaxFields = 4;
    internal const int MaxEdge = 1100;
    internal const int MaxPixels = MaxEdge * MaxEdge;
    internal const int BudgetMs = 3000;
    internal bool FadedRecovery => fadedRecovery;
    internal bool ReviewTokens => reviewTokens;
    private readonly record struct FieldKey(int Page, int Turn, Area Region, bool Designation, bool English, RecoveryAlphabet Alphabet);
    private readonly Dictionary<FieldKey, (OcrReading Linear, OcrReading Binary)?> observed = [];
    // A focused compare and a whole-field faded re-read share admission. Do not retain source rasters here.
    private readonly HashSet<FieldKey> focused = [];
    private bool CanReadNewField => observed.Count + focused.Count < MaxFields && spent.ElapsedMilliseconds < BudgetMs;
    private readonly Stopwatch spent = new();
    private int locatorAttempts;

    internal ScanTitle[] Locate(Func<CancellationToken, IEnumerable<ScanTitle>> find, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        if (!FadedRecovery || locatorAttempts >= 2 || spent.ElapsedMilliseconds >= BudgetMs) return [];
        locatorAttempts++;
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(token);
        limit.CancelAfter(TimeSpan.FromMilliseconds(Math.Max(1, BudgetMs - spent.ElapsedMilliseconds)));
        spent.Start();
        try
        {
            var result = find(limit.Token).ToArray();
            limit.Token.ThrowIfCancellationRequested();
            log?.Info("OCR.Adaptive", $"Locator=Faded; Attempt={locatorAttempts}; StampCount={result.Length}");
            return result;
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested && limit.IsCancellationRequested)
        {
            return [];
        }
        catch (Exception ex) when (ex is IOException or InvalidOperationException or ArgumentException or InvalidDataException)
        {
            token.ThrowIfCancellationRequested();
            log?.Info("OCR.Adaptive", $"Locator=Unavailable; Error={ex.GetType().Name}");
            return [];
        }
        finally { spent.Stop(); }
    }

    internal RecoveryResult TryRead(int page, int turn, Area region, bool designation, OcrReading baseline,
        Func<CancellationToken, Raster> render, Func<Raster, CancellationToken, OcrReading> read, CancellationToken token,
        bool preferEnglish = false, RecoveryAlphabet alphabet = RecoveryAlphabet.English)
    {
        token.ThrowIfCancellationRequested();
        var original = new RecoveryResult(baseline, RecoveryDecision.Retained);
        if (!FadedRecovery || !region.IsValid || baseline.Text.Length != 0 && baseline.Confidence >= .80) return original;
        // Repeated template hits can point at exactly the same page-space ROI. Reuse readings,
        // not decisions: another caller may bring different baseline evidence.
        var key = new FieldKey(page, turn, region, designation, preferEnglish, alphabet);
        if (focused.Contains(key)) return original;
        if (observed.TryGetValue(key, out var cached))
            return cached.HasValue ? Decide(baseline, cached.Value.Linear, cached.Value.Binary, designation, alphabet, ReviewTokens) : original;
        if (!CanReadNewField) return original;
        observed.Add(key, null);

        // This is a soft admission deadline. A running native PDFium/ONNX call is not preempted.
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(token);
        limit.CancelAfter(TimeSpan.FromMilliseconds(Math.Max(1, BudgetMs - spent.ElapsedMilliseconds)));
        var t = limit.Token;
        var started = spent.ElapsedMilliseconds;
        spent.Start();
        try
        {
            var raster = render(t);
            var pair = MakeViews(raster, t);
            if (pair is null) { Trace("no-faded-ink", 0); return original; }
            var linear = read(pair.Value.Linear, t);
            t.ThrowIfCancellationRequested();
            if (string.IsNullOrWhiteSpace(linear.Raw)) { Trace("no-linear-text", 1); return original; }
            var binary = read(pair.Value.Binary, t);
            t.ThrowIfCancellationRequested();
            observed[key] = (linear, binary);
            var decision = Decide(baseline, linear, binary, designation, alphabet, ReviewTokens);
            Trace(decision.Decision.ToString(), 2);
            return decision;
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested && limit.IsCancellationRequested)
        {
            Trace("time-limit", null);
            return original;
        }
        catch (Exception ex) when (ex is IOException or InvalidOperationException or ArgumentException or
            InvalidDataException or Microsoft.ML.OnnxRuntime.OnnxRuntimeException)
        {
            // A failed optional pass must not discard a valid baseline page.
            token.ThrowIfCancellationRequested();
            Trace("unavailable-" + ex.GetType().Name, null);
            return original;
        }
        finally { spent.Stop(); }

        void Trace(string result, int? passes) => log?.Info("OCR.Adaptive", FormattableString.Invariant(
            $"Page={page}; Turn={turn}; Field={(designation ? "designation" : "name")}; ROI={region.X:F4},{region.Y:F4},{region.Width:F4},{region.Height:F4}; Result={result}; Views={passes}; ElapsedMs={spent.ElapsedMilliseconds - started}"));
    }

    internal FocusDecision TryFocus(int page, int turn, Area region, OcrReading baseline,
        Func<Raster, CancellationToken, OcrReading> read, CancellationToken token, RecoveryAlphabet alphabet)
    {
        token.ThrowIfCancellationRequested();
        if (!ReviewTokens || !region.IsValid || baseline.Tokens?.Source is not { } source) return FocusDecision.NoGrounding;
        var key = new FieldKey(page, turn, region, true, false, alphabet);
        if (!CanReadNewField || focused.Contains(key) || observed.ContainsKey(key)) return FocusDecision.Skipped;
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(token);
        limit.CancelAfter(TimeSpan.FromMilliseconds(Math.Max(1, BudgetMs - spent.ElapsedMilliseconds)));
        var t = limit.Token;
        spent.Start();
        try
        {
            var request = FocusedOcr.TryCreate(source, baseline.Raw, t);
            if (request is null) return FocusDecision.NoGrounding;
            focused.Add(key);
            t.ThrowIfCancellationRequested();
            OcrReading reread;
            using (OcrPerformanceProfile.MeasureWork("FocusedRecovery"))
                reread = read(request.Crop, t);
            t.ThrowIfCancellationRequested();
            // The context crop is from the exact selected field raster, not a page corner.
            log?.Info("OCR.AdaptiveSymbol", FormattableString.Invariant(
                $"Page={page}; Turn={turn}; CropPx={request.X},{request.Y},{request.Crop.Width},{request.Crop.Height}"));
            return FocusedOcr.Compare(request, reread);
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested && limit.IsCancellationRequested)
        {
            return FocusDecision.Unconfirmed;
        }
        catch (Exception ex) when (ex is IOException or InvalidOperationException or ArgumentException or
            InvalidDataException or Microsoft.ML.OnnxRuntime.OnnxRuntimeException)
        {
            token.ThrowIfCancellationRequested();
            return FocusDecision.Unconfirmed;
        }
        finally { spent.Stop(); }
    }

    internal static RecoveryResult Decide(OcrReading baseline, OcrReading linear, OcrReading binary, bool designation,
        RecoveryAlphabet alphabet = RecoveryAlphabet.English, bool requireTokens = false)
    {
        var retained = new RecoveryResult(baseline, RecoveryDecision.Retained);
        var a = linear.Raw.Trim();
        var b = binary.Raw.Trim();
        if (a.Length == 0 || b.Length == 0) return retained;
        var existing = baseline.Raw.Trim();
        if (!string.Equals(a, b, StringComparison.Ordinal) ||
            existing.Length > 0 && !string.Equals(existing, a, StringComparison.Ordinal))
            return new(baseline, RecoveryDecision.Conflict);
        if (baseline.Text.Length != 0 || existing.Length != 0) return retained;
        if (designation && alphabet != RecoveryAlphabet.English && AmbiguousScript(a, alphabet == RecoveryAlphabet.Bilingual)) return new(baseline, RecoveryDecision.Conflict);

        var confidence = Math.Min(linear.Confidence, binary.Confidence);
        if (!double.IsFinite(confidence) || confidence < .75 || a.Length is < 2 or > 160 ||
            a.Any(c => char.IsControl(c) || c == '\uFFFD') ||
            (designation ? !a.Any(char.IsDigit) : a.Count(char.IsLetter) < 2)) return retained;

        // Never introduce a glyph by model-language post-processing, assembly suffix rules, mask or dictionary.
        // Only harmless formatting is allowed on these new suggestions; existing candidates are untouched.
        var normal = designation ? DrawingAnalyzer.NormalizeDesignation(a) : DrawingAnalyzer.NormalizeName(a);
        var legacy = designation ? DrawingAnalyzer.NormalizeDesignation(a, ocr: true) : DrawingAnalyzer.NormalizeOcrName(a);
        if (!string.Equals(normal, legacy, StringComparison.Ordinal)) return retained;
        if (requireTokens && (linear.Tokens is not { Uncertain: false } || binary.Tokens is not { Uncertain: false }))
            return new(baseline, RecoveryDecision.TokenUncertain);
        return new(new(a, confidence, Math.Min(linear.Score, binary.Score), a), RecoveryDecision.Recovered);
    }

    // A Cyrillic/bilingual recognizer can agree with itself on identical-looking Latin letters.
    // In a newly recovered code a mixed-script token or a wholly confusable Latin group has no script proof.
    // Abstain, do not transliterate. Explicit English-only mode is not subject to this gate.
    private static bool AmbiguousScript(string value, bool bilingual)
    {
        const string lookalikes = "ABCEHKMOPTXYaceopxy";
        const string cyrillicLookalikes = "АВСЕНКМОРТХУасеорху";
        for (int i = 0; i < value.Length;)
        {
            if (!char.IsLetter(value[i])) { i++; continue; }
            bool latin = false, cyr = false, distinctLatin = false, distinctCyr = false;
            while (i < value.Length && char.IsLetter(value[i]))
            {
                var c = value[i++];
                if (c is >= 'A' and <= 'Z' or >= 'a' and <= 'z')
                {
                    latin = true;
                    if (!lookalikes.Contains(c)) distinctLatin = true;
                }
                else if (c is >= '\u0400' and <= '\u052f') { cyr = true; if (!cyrillicLookalikes.Contains(c)) distinctCyr = true; }
            }
            if (latin && (cyr || !distinctLatin) || bilingual && cyr && !distinctCyr) return true;
        }
        return false;
    }

    internal static (Raster Linear, Raster Binary)? MakeViews(Raster image, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        long pixels = (long)image.Width * image.Height;
        if (image.Width < 3 || image.Height < 3 || pixels > MaxPixels || image.Pixels.Length != 4 * pixels)
            return null;
        var n = (int)pixels;
        // PDF renderer can leave part of the border rule inside a narrowly inset field.
        // Mask only nearly continuous dark rows/columns at its margins, never a glyph-sized stroke.
        var borderRows = new bool[image.Height];
        var borderCols = new bool[image.Width];
        for (int y = 0; y < image.Height; y++)
        {
            token.ThrowIfCancellationRequested();
            if (y >= image.Height * .08 && y < image.Height * .92) continue;
            int dark = 0;
            for (int x = 0; x < image.Width; x++)
                if (RawGray(y * image.Width + x) < 198) dark++;
            if (dark >= .85 * image.Width)
                for (int dy = Math.Max(0, y - 1); dy <= Math.Min(y + 1, image.Height - 1); dy++) borderRows[dy] = true;
        }
        for (int x = 0; x < image.Width; x++)
        {
            if (x >= image.Width * .08 && x < image.Width * .92) continue;
            int dark = 0;
            for (int y = 0; y < image.Height; y++)
                if (RawGray(y * image.Width + x) < 198) dark++;
            if (dark >= .85 * image.Height)
                for (int dx = Math.Max(0, x - 1); dx <= Math.Min(x + 1, image.Width - 1); dx++) borderCols[dx] = true;
        }
        var histogram = new int[256];
        for (var i = 0; i < n; i++)
        {
            if ((i & 16383) == 0) token.ThrowIfCancellationRequested();
            histogram[Gray(i)]++;
        }
        var lo = Quantile(.0075);
        var hi = Quantile(.975);
        // Only a narrow range of light ink on light paper, not blank or already high-contrast material.
        if (lo < 132 || hi < 180 || hi - lo is < 8 or > 115) return null;
        long total = 0;
        for (var g = 0; g < 256; g++) total += (long)histogram[g] * g;
        int split = lo, weight = 0;
        long sum = 0;
        double best = -1;
        for (int g = 0; g < 255; g++)
        {
            weight += histogram[g]; sum += (long)histogram[g] * g;
            if (g < lo || g >= hi || weight < n * .005 || weight > n * .45) continue;
            var diff = (double)sum / weight - (double)(total - sum) / (n - weight);
            var between = (double)weight * (n - weight) * diff * diff;
            if (between > best) { best = between; split = g; }
        }
        if (best <= 0) return null;
        var linear = new byte[n * 4];
        var binary = new byte[n * 4];
        bool distinct = false;
        var rows = new int[image.Height];
        var cols = new int[image.Width];
        int ink = 0;
        for (var i = 0; i < n; i++)
        {
            if ((i & 16383) == 0) token.ThrowIfCancellationRequested();
            var g = Gray(i);
            var value = (byte)Math.Clamp((g - lo) * 255 / (hi - lo), 0, 255);
            byte mask = (byte)(g <= split ? 0 : 255);
            distinct |= mask != value;
            if (mask == 0) { rows[i / image.Width]++; cols[i % image.Width]++; ink++; }
            int k = i * 4;
            linear[k] = linear[k+1] = linear[k+2] = value;
            binary[k] = binary[k+1] = binary[k+2] = mask;
            linear[k+3] = binary[k+3] = 255;
        }
        if (!distinct || ink == 0) return null;
        // White noise fills rows almost uniformly; tables put most ink in long straight rules.
        int lineInk = 0;
        for (int y = 0; y < image.Height; y++)
        {
            if ((y & 31) == 0) token.ThrowIfCancellationRequested();
            for (int x = 0; x < image.Width; x++)
                if (binary[(y * image.Width + x) * 4] == 0 &&
                    (rows[y] >= image.Width * .85 || cols[x] >= image.Height * .85)) lineInk++;
        }
        Array.Sort(rows);
        if (lineInk >= ink * .35 || rows[(rows.Length - 1) * 15 / 100] > rows[^1] * .4) return null;
        return (new Raster(image.Width, image.Height, linear), new Raster(image.Width, image.Height, binary));

        int Gray(int i) => borderRows[i / image.Width] || borderCols[i % image.Width] ? 255 : RawGray(i);
        int RawGray(int i)
        {
            var k = i * 4;
            return (29 * image.Pixels[k] + 150 * image.Pixels[k + 1] + 77 * image.Pixels[k + 2] + 128) >> 8;
        }
        int Quantile(double rank)
        {
            int target = Math.Max(1, (int)Math.Ceiling(n * rank)), count = 0;
            for (int k = 0; k < histogram.Length; k++) if ((count += histogram[k]) >= target) return k;
            return 255;
        }
    }
}
