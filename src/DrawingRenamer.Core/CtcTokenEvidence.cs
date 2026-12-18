namespace DrawingRenamer;

// Model scores and frame indices, not calibrated likelihoods or page coordinates.
internal readonly record struct CtcFrameEvidence(int Frame, int WinnerIndex, float WinnerScore,
    int RivalIndex, string RivalText, float RivalScore)
{
    internal float Margin => WinnerScore - RivalScore;
}

internal readonly record struct CtcToken(string Text, int StartFrame, int EndFrame,
    CtcFrameEvidence Emission, CtcFrameEvidence Weakest, CtcFrameEvidence? ClosestLookalikeRival)
{
    internal float WinnerScore => Emission.WinnerScore;
    internal int RivalIndex => Emission.RivalIndex;
    internal string RivalText => Emission.RivalText;
    internal float Margin => Emission.Margin;
    internal float MinimumMargin => Weakest.Margin;
}

// InputStepPixels must come from the known model geometry, not merely a divisible shape.
// SourceEdge0 and SourcePixelsPerInput describe the actual line-resize transform in the
// oriented crop's pixel coordinates (not PDF fractions, not page coordinates).
internal readonly record struct CtcLineProjection(bool UprightUnsheared, int RasterWidth, int LineLeft,
    int LineRight, int TensorWidth, int ResizedWidth, int InputStepPixels, double SourceEdge0,
    double SourcePixelsPerInput);

// Half-open, nominal input column interval. This is not a glyph box and is not
// sufficient to crop/re-read a glyph without separate image evidence and anchors.
internal readonly record struct CtcNominalPixelSpan(int Left, int Right);

internal static class CtcTokenEvidence
{
    private const int MaxFrames = 1024;
    private const int MaxClasses = 4096;
    private const int MaxScores = 1_048_576;
    private const int MaxTokenLength = 32;
    private static readonly string[] Lookalikes =
        ["ОOоo0", "ВB8", "Зз3", "Бб6", "СCсc", "РPрp", "НH", "ИN", "I1lІ",
         "АAаa", "ЕEеe", "КK", "МM", "ТT", "УYуy", "ХXхx"];

    // Optional sidecar for the existing CTC greedy decoder. No rescoring, normalization,
    // substitution, or authority to accept an OCR result. Whitespace stays in the token
    // stream: the legacy string is concat(Text).Trim(), and its mean uses every emission.
    // Unknown shapes, malformed scores, or an all-blank path give no evidence.
    internal static CtcToken[] Analyze(ReadOnlySpan<float> scores, IReadOnlyList<string> alphabet,
        CancellationToken token = default)
    {
        token.ThrowIfCancellationRequested();
        var classes = alphabet.Count;
        if (classes is < 2 or > MaxClasses || scores.Length is 0 or > MaxScores ||
            scores.Length % classes != 0 || scores.Length / classes > MaxFrames ||
            alphabet[0] != "") return [];

        for (var i = 1; i < classes; i++)
        {
            if ((i & 255) == 0) token.ThrowIfCancellationRequested();
            if (alphabet[i] is not { Length: > 0 and <= MaxTokenLength }) return [];
        }

        var frames = scores.Length / classes;
        var tokens = new List<CtcToken>();
        CtcFrameEvidence emission = default, weakest = default;
        CtcFrameEvidence? closestLookalike = null;
        var previous = 0;
        for (var frame = 0; frame < frames; frame++)
        {
            if ((frame & 15) == 0) token.ThrowIfCancellationRequested();
            var row = scores.Slice(frame * classes, classes);
            if (!IsScore(row[0]) || !IsScore(row[1])) return [];
            // Strict comparisons preserve the legacy winner and make rival ties prefer
            // the earliest index as well (including blank).
            var (winner, rival) = row[1] > row[0] ? (1, 0) : (0, 1);
            for (var c = 2; c < classes; c++)
            {
                if (!IsScore(row[c])) return [];
                if (row[c] > row[winner]) (winner, rival) = (c, winner);
                else if (row[c] > row[rival]) rival = c;
            }
            if (row[winner] <= 0) return [];

            if (winner != previous && previous != 0)
                tokens.Add(new(alphabet[previous], emission.Frame, frame, emission, weakest, closestLookalike));

            if (winner != 0)
            {
                var current = new CtcFrameEvidence(frame, winner, row[winner], rival, alphabet[rival], row[rival]);
                if (winner != previous)
                {
                    emission = weakest = current;
                    closestLookalike = null;
                }
                else if (current.Margin < weakest.Margin) weakest = current;

                // Only an actual top-2 rival is recorded; no dictionary-based replacement
                // and no suggestion that a missing rival rules out a similar-looking glyph.
                if (rival != 0 && AreKnownLookalikes(alphabet[winner], alphabet[rival]) &&
                    (closestLookalike is not { } old || current.Margin < old.Margin))
                    closestLookalike = current;
            }
            previous = winner;
        }
        token.ThrowIfCancellationRequested();
        if (previous != 0)
            tokens.Add(new(alphabet[previous], emission.Frame, frames, emission, weakest, closestLookalike));
        return tokens.ToArray();
    }

    internal static bool AreKnownLookalikes(string a, string b)
    {
        if (a.Length != 1 || b.Length != 1 || a[0] == b[0]) return false;
        foreach (var group in Lookalikes)
            if (group.Contains(a[0]) && group.Contains(b[0])) return true;
        return false;
    }

    internal static CtcNominalPixelSpan? Project(CtcToken token, int frameCount, CtcLineProjection geometry)
    {
        if (!geometry.UprightUnsheared || frameCount is < 1 or > MaxFrames ||
            token.StartFrame < 0 || token.EndFrame <= token.StartFrame || token.EndFrame > frameCount ||
            geometry.LineLeft < 0 || geometry.LineRight <= geometry.LineLeft || geometry.LineRight > geometry.RasterWidth ||
            geometry.InputStepPixels <= 0 || (long)frameCount * geometry.InputStepPixels != geometry.TensorWidth ||
            geometry.ResizedWidth <= 0 || geometry.ResizedWidth > geometry.TensorWidth ||
            !double.IsFinite(geometry.SourceEdge0) || !double.IsFinite(geometry.SourcePixelsPerInput) ||
            geometry.SourcePixelsPerInput <= 0) return null;

        var contentEnd = geometry.SourceEdge0 + geometry.ResizedWidth * geometry.SourcePixelsPerInput;
        if (!double.IsFinite(contentEnd) || geometry.SourceEdge0 > geometry.LineLeft ||
            contentEnd < geometry.LineRight) return null;

        // A run touching or crossing the constant right padding has no valid projection.
        var inputRight = (long)token.EndFrame * geometry.InputStepPixels;
        if (geometry.ResizedWidth < geometry.TensorWidth && inputRight >= geometry.ResizedWidth) return null;

        var a = geometry.SourceEdge0 + (long)token.StartFrame * geometry.InputStepPixels * geometry.SourcePixelsPerInput;
        var b = geometry.SourceEdge0 + inputRight * geometry.SourcePixelsPerInput;
        if (!double.IsFinite(a) || !double.IsFinite(b) ||
            a < geometry.LineLeft || b > geometry.LineRight || b <= a) return null;

        // Pixel edges are in the same raster coordinates as line.Left/Right.
        return new((int)Math.Floor(a), (int)Math.Ceiling(b));
    }

    private static bool IsScore(float value) => float.IsFinite(value) && value is >= 0 and <= 1;
}
