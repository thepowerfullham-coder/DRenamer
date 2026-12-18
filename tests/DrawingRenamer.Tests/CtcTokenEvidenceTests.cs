namespace DrawingRenamer;

public sealed class CtcTokenEvidenceTests
{
    [Fact]
    public void StrictGreedyParityPreservesWhitespaceUnicodeRepeatsAndLegacyMean()
    {
        string[] dictionary = ["", " ", "Р", "e\u0301", "3"];
        float[] scores =
        [
            .01f, .84f, .05f, .05f, .05f,
            .01f, .07f, .75f, .08f, .09f,
            .10f, .01f, .62f, .21f, .06f,
            .77f, .01f, .17f, .04f, .01f,
            .08f, .01f, .73f, .01f, .17f,
            .10f, .15f, .21f, .44f, .10f,
            .05f, .12f, .11f, .02f, .70f,
            .04f, .87f, .03f, .02f, .04f
        ];
        var snapshot = (float[])scores.Clone();
        var evidence = CtcTokenEvidence.Analyze(scores, dictionary);

        Assert.Collection(evidence,
            first => { Assert.Equal(" ", first.Text); Assert.Equal(0, first.StartFrame); Assert.Equal(1, first.EndFrame); },
            firstR => { Assert.Equal("Р", firstR.Text); Assert.Equal(1, firstR.StartFrame); Assert.Equal(3, firstR.EndFrame); },
            secondR => { Assert.Equal("Р", secondR.Text); Assert.Equal(4, secondR.StartFrame); Assert.Equal(5, secondR.EndFrame); },
            acute => { Assert.Equal("e\u0301", acute.Text); Assert.Equal(5, acute.StartFrame); Assert.Equal(6, acute.EndFrame); },
            digit => { Assert.Equal("3", digit.Text); Assert.Equal(6, digit.StartFrame); Assert.Equal(7, digit.EndFrame); },
            last => { Assert.Equal(" ", last.Text); Assert.Equal(7, last.StartFrame); Assert.Equal(8, last.EndFrame); });
        Assert.Equal("РРe\u03013", string.Concat(evidence.Select(x => x.Text)).Trim());
        Assert.Equal(new float[] { .84f, .75f, .73f, .44f, .70f, .87f }.Average(x => (double)x),
            evidence.Average(x => (double)x.WinnerScore));
        Assert.Equal(snapshot, scores);
    }

    [Fact]
    public void ExposesFirstWinnerWeakestFrameAndActualClosestLookalikeWithoutReplacingText()
    {
        var unique = Assert.Single(CtcTokenEvidence.Analyze(
        [
            .005f, .960f, .020f, .014f, .001f,
            .450f, .460f, .075f, .014f, .001f,
            .004f, .503f, .490f, .002f, .001f,
            .991f, .003f, .002f, .003f, .001f
        ], ["", "0", "О", "O", " "]));
        Assert.Equal("0", unique.Text);
        Assert.Equal(0, unique.StartFrame);
        Assert.Equal(3, unique.EndFrame);
        Assert.Equal(.960f, unique.WinnerScore);
        Assert.Equal(2, unique.RivalIndex);
        Assert.Equal("О", unique.RivalText);
        Assert.Equal(.960f - .020f, unique.Margin);

        Assert.Equal(1, unique.Weakest.Frame);
        Assert.Equal(0, unique.Weakest.RivalIndex); // blank boundary, not a glyph to substitute
        Assert.Equal("", unique.Weakest.RivalText);
        Assert.Equal(.460f - .450f, unique.MinimumMargin);
        var rival = Assert.IsType<CtcFrameEvidence>(unique.ClosestLookalikeRival);
        Assert.Equal(2, rival.Frame);
        Assert.Equal("О", rival.RivalText);
        Assert.Equal(.503f - .490f, rival.Margin);
    }

    [Fact]
    public void EqualScoresGiveEarlierClassForWinnerAndRival()
    {
        var token = Assert.Single(CtcTokenEvidence.Analyze(
        [
            .47f, .47f, .04f, .02f, // blank wins by lower index
            .01f, .46f, .46f, .07f // class 1 wins tie, class 2 is rival
        ], ["", "C", "С", "X"]));
        Assert.Equal(1, token.StartFrame);
        Assert.Equal(2, token.EndFrame);
        Assert.Equal("C", token.Text);
        Assert.Equal("С", token.RivalText);
        Assert.Equal(0f, token.MinimumMargin);
        var other = Assert.Single(CtcTokenEvidence.Analyze([.03f, .05f, .05f, .87f], ["", "C", "С", "X"]));
        Assert.Equal("X", other.Text);
        Assert.Equal(1, other.RivalIndex);
        Assert.Null(other.ClosestLookalikeRival);
    }

    [Theory]
    [InlineData("О", "0")]
    [InlineData("В", "8")]
    [InlineData("З", "3")]
    [InlineData("Б", "6")]
    [InlineData("C", "С")]
    [InlineData("P", "Р")]
    [InlineData("H", "Н")]
    [InlineData("И", "N")]
    [InlineData("I", "1")]
    [InlineData("1", "l")]
    public void LooksAlikeIsSymmetricEvidenceWithoutStringChanges(string a, string b)
    {
        Assert.True(CtcTokenEvidence.AreKnownLookalikes(a, b));
        Assert.True(CtcTokenEvidence.AreKnownLookalikes(b, a));
        Assert.False(CtcTokenEvidence.AreKnownLookalikes(a, a));
        Assert.False(CtcTokenEvidence.AreKnownLookalikes(a, ""));
        Assert.False(CtcTokenEvidence.AreKnownLookalikes(a, b + b));

        var token = Assert.Single(CtcTokenEvidence.Analyze([.09f, .46f, .45f], ["", a, b]));
        Assert.Equal(a, token.Text);
        Assert.Equal(b, token.ClosestLookalikeRival?.RivalText);
    }

    [Fact]
    public void AThirdClassIsNotManufacturedAsTheTopTwoLookalike()
    {
        var token = Assert.Single(CtcTokenEvidence.Analyze([.34f, .36f, .30f], ["", "0", "O"]));
        Assert.Equal("0", token.Text);
        Assert.Equal(0, token.RivalIndex);
        Assert.Null(token.ClosestLookalikeRival);
    }

    [Fact]
    public void InvalidEvidenceIsAtomicAndCancellationPropagates()
    {
        string[] alphabet = ["", "Р"];
        Assert.Empty(CtcTokenEvidence.Analyze([.9f, .1f], alphabet));
        Assert.Empty(CtcTokenEvidence.Analyze([.1f, .9f, .1f], alphabet));
        Assert.Empty(CtcTokenEvidence.Analyze([.1f], [""]));
        Assert.Empty(CtcTokenEvidence.Analyze([.1f, .9f], ["?", "Р"]));
        Assert.Empty(CtcTokenEvidence.Analyze([.1f, .9f], ["", ""]));
        Assert.Empty(CtcTokenEvidence.Analyze([.1f, .9f], ["", null!]));
        Assert.Empty(CtcTokenEvidence.Analyze([.1f, .9f], ["", new string('A', 33)]));
        Assert.Empty(CtcTokenEvidence.Analyze(Enumerable.Repeat(.5f, 2050).ToArray(), alphabet));
        foreach (var invalid in new[] { float.NaN, float.NegativeInfinity, float.PositiveInfinity, -.01f, 1.01f })
            Assert.Empty(CtcTokenEvidence.Analyze([.1f, .9f, invalid, .8f], alphabet));
        Assert.Empty(CtcTokenEvidence.Analyze([.1f, .9f, 0, 0], alphabet));

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        Assert.Throws<OperationCanceledException>(() => CtcTokenEvidence.Analyze([.1f, .9f], alphabet, cts.Token));
    }

    [Fact]
    public void RandomizedFrameRowsGiveExactlyTheLegacyGreedyEmissions()
    {
        var random = new Random(92687);
        string[] alphabet = ["", "А", "A", "B", "е\u0301", " ", "0", "О"];
        for (var trial = 0; trial < 200; trial++)
        {
            var rows = Enumerable.Range(0, random.Next(1, 200))
                .Select(_ => Enumerable.Range(0, alphabet.Length).Select(_ => random.Next(1, 11) * .1f).ToArray())
                .ToArray();
            var legacy = new List<(int Index, float Confidence)>();
            var last = 0;
            foreach (var row in rows)
            {
                var argmax = Array.IndexOf(row, row.Max()); // first index wins ties
                if (argmax != 0 && argmax != last) legacy.Add((argmax, row[argmax]));
                last = argmax;
            }
            var tokens = CtcTokenEvidence.Analyze(rows.SelectMany(row => row).ToArray(), alphabet);
            Assert.Equal(legacy.ToArray(), tokens.Select(t => (t.Emission.WinnerIndex, t.WinnerScore)).ToArray());
            Assert.Equal(string.Concat(legacy.Select(x => alphabet[x.Index])).Trim(),
                string.Concat(tokens.Select(x => x.Text)).Trim());
        }
    }

    [Fact]
    public void ProjectsOnlyNominalHalfOpenPixelEdgesForVerifiedGeometry()
    {
        var token = Assert.Single(CtcTokenEvidence.Analyze([1, 0, 1, 0, .1f, .9f, .1f, .9f], ["", "А"]));
        var geometry = new CtcLineProjection(true, 100, 14, 86, 320, 104, 4, 11.25, .75);
        Assert.Equal(new CtcNominalPixelSpan(17, 24), CtcTokenEvidence.Project(token, 80, geometry));
        Assert.Equal(new CtcNominalPixelSpan(17, 23), CtcTokenEvidence.Project(token, 80,
            geometry with { SourceEdge0 = 11, ResizedWidth = 100 }));
    }

    [Fact]
    public void ProjectionFailsClosedOnPaddingShapeShearAndLineClipping()
    {
        var evidence = new CtcFrameEvidence(2, 1, .9f, 0, "", .1f);
        var token = new CtcToken("А", 2, 4, evidence, evidence, null);
        var mapping = new CtcLineProjection(true, 100, 14, 86, 320, 104, 4, 11, .75);
        Assert.NotNull(CtcTokenEvidence.Project(token, 80, mapping));
        Assert.Null(CtcTokenEvidence.Project(token, 80, mapping with { UprightUnsheared = false }));
        Assert.Null(CtcTokenEvidence.Project(token, 81, mapping));
        Assert.Null(CtcTokenEvidence.Project(token, 80, mapping with { InputStepPixels = 3 }));
        Assert.Null(CtcTokenEvidence.Project(token, 80, mapping with { SourcePixelsPerInput = 0 }));
        Assert.Null(CtcTokenEvidence.Project(token, 80, mapping with { SourcePixelsPerInput = double.MaxValue }));
        Assert.Null(CtcTokenEvidence.Project(token, 80, mapping with { SourceEdge0 = double.NaN }));
        Assert.Null(CtcTokenEvidence.Project(token, 80, mapping with { SourceEdge0 = 18 }));
        Assert.Null(CtcTokenEvidence.Project(token, 80, mapping with { LineLeft = 18 }));
        Assert.Null(CtcTokenEvidence.Project(token, 80, mapping with { LineRight = 20 }));
        Assert.Null(CtcTokenEvidence.Project(token, 80, mapping with { RasterWidth = 80 }));
        Assert.Null(CtcTokenEvidence.Project(token, 80, mapping with { LineRight = 90 }));
        Assert.Null(CtcTokenEvidence.Project(token with { StartFrame = 24, EndFrame = 26 }, 80,
            mapping with { LineRight = 89 })); // exact padding boundary
        Assert.Null(CtcTokenEvidence.Project(token with { StartFrame = 24, EndFrame = 27 }, 80, mapping));
        Assert.Null(CtcTokenEvidence.Project(token with { StartFrame = -1 }, 80, mapping));
        Assert.Null(CtcTokenEvidence.Project(token with { EndFrame = 2 }, 80, mapping));
    }
}
