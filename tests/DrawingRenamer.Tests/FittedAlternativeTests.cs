namespace DrawingRenamer.Tests;

public sealed class FittedAlternativeTests
{
    private static readonly Area Frame = new(.10, .45, .80, .40);
    private static readonly TitleTemplate Template = TitleTemplate.Defaults[1];
    private static readonly Area Cell = Template.Designation.Inside(Frame);
    private static readonly Area NameCell = Template.Title.Inside(Frame).Inset(.12);

    private static Candidate Read(string d, double inset = .1, string name = "Втулка") =>
        new(d, name, 1, 0, new(Cell.Inset(inset), NameCell, Frame), "OCR", .91)
        {
            Template = Template, StampGeometry = StampGeometry.Fitted, NameOcrConfidence = .96, NameOcrScore = .96,
            OcrDesignationReading = DesignationReading.FromOcr(d, .91, .91), OcrScore = 1.87, DesignationFromOcr = true
        };

    private static FittedPairAlternative? Alt(Candidate primary, params Candidate[] accepted) =>
        StampReview.OtherFittedPair(primary, accepted, new HashSet<Candidate>(accepted, ReferenceEqualityComparer.Instance));

    [Theory]
    [InlineData("КД-7.5", "КД-77.5")] // An extra repeated digit is not safer than a missing one.
    [InlineData("КД-77.5", "КД-7.5")]
    [InlineData("КД-7.5", "КД-1.5")]
    public void ReportsAnAlreadyReadPairWithoutRankingByLengthScoreOrNumberOfAliases(string current, string different)
    {
        var main = Read(current);
        var other = Read(different, .14) with { Template = TitleTemplate.Defaults[4], OcrScore = .90 };
        var repeat = other with { OcrScore = .81 };
        Assert.Equal(new FittedPairAlternative(1, 0, current, different, main.Name), Alt(main, main, other, repeat));
        Assert.Equal(Alt(main, main, other), Alt(main, repeat, other, main));
        Assert.Null(Alt(main, main, main with { OcrScore = .82 }));
        Assert.Null(Alt(main, main, other, Read("КД-37.5", .13)));
    }

    [Fact]
    public void CandidateCannotBorrowTheVoteOfADirectNameRefitOrAnUnrelatedRegion()
    {
        var main = Read("КД-7.5");
        var other = Read("КД-77.5", .14);
        var sameValuesButNotThisObservation = other with { };
        var witnesses = new HashSet<Candidate>([main, sameValuesButNotThisObservation], ReferenceEqualityComparer.Instance);
        Assert.Null(StampReview.OtherFittedPair(main, [main, other], witnesses));
        Assert.Null(Alt(main, main, other with { StampGeometry = StampGeometry.Grid }));
        Assert.Null(Alt(main, main, other with { OcrDesignationReading = null }));
        Assert.Null(Alt(main, main, other with { Turn = 2 }));
        Assert.Null(Alt(main, main, other with { Page = 2 }));
        Assert.Null(Alt(main, main, other with { Name = "Втулка 2" }));
        Assert.Null(Alt(main, main, other with { Regions = other.Regions with { Name = NameCell.Inset(.001) } }));
        Assert.Null(Alt(main, main, other with { Regions = other.Regions with { TitleBlock = Frame with { X = Frame.X + .001 } } }));
        Assert.Null(Alt(main, main, other with { Regions = other.Regions with { Designation = main.Regions.Designation } }));
        Assert.Null(Alt(main, main, other with { Regions = other.Regions with { Designation = new(.12,.46,.03,.02) } }));
        var left = Cell with { Width = Cell.Width * .3 };
        var right = Cell with { X = Cell.Right - left.Width, Width = left.Width };
        var a = main with { Regions = main.Regions with { Designation = left.Inset(.05) } };
        Assert.Null(Alt(a, a, other with { Regions = other.Regions with { Designation = right.Inset(.05) } }));
        Assert.Null(Alt(main, main, other with { Template = Template with { PageTurn = 0 } }));
    }

    [Fact]
    public void TwoDifferentRawNamesRefittedFromTwoDirectAliasesDoNotCountAsAReadPair()
    {
        var a = Read("КД-7.5", .10, "Строка А") with { NameOcrScore = .42 };
        var b = Read("КД-77.5", .13, "Строка Б") with { NameOcrScore = .57 };
        var region = NameCell.Inset(.08);
        Candidate Refine(Candidate raw)
        {
            var direct = Read(raw.Designation, .16, "Втулка") with { StampGeometry = StampGeometry.Grid,
                Regions = raw.Regions with { Name = region }, NameOcrScore = .98 };
            return DrawingAnalyzer.RefineFittedFields(raw, [direct]);
        }
        var x = Refine(a);
        var y = Refine(b);
        Assert.Equal(x.Name, y.Name);
        Assert.Equal(x.Regions.Name, y.Regions.Name);
        Assert.False(StampReview.GenuineFittedPair(a, x));
        Assert.False(StampReview.GenuineFittedPair(b, y));
        Assert.False(StampReview.GenuineFittedPair(a, a with { Regions = a.Regions with { Name = region } }));
        Assert.False(StampReview.GenuineFittedPair(a, a with { Regions = a.Regions with { Designation = Cell } }));
        Assert.False(StampReview.GenuineFittedPair(a, a with { Designation = "КД.7.5" }));
        Assert.False(StampReview.GenuineFittedPair(a with { NameOcrConfidence = null }, a));
        Assert.True(StampReview.GenuineFittedPair(a, a with { NameOcrScore = .44 }));
        var observed = new HashSet<Candidate>(ReferenceEqualityComparer.Instance);
        if (StampReview.GenuineFittedPair(a, x)) observed.Add(x);
        if (StampReview.GenuineFittedPair(b, y)) observed.Add(y);
        Assert.Null(StampReview.OtherFittedPair(x, [x, y], observed));
    }

    [Fact]
    public async Task CopyOnlyAlternativeNeverChangesAFieldGroupGeometryOrTheOriginalBulkConfirmation()
    {
        var dir = Directory.CreateTempSubdirectory("fitted-copy-");
        try
        {
            var model = new MainViewModel(Path.Combine(dir.FullName, "settings.json"));
            var paths = Enumerable.Range(1, 2).Select(i => Path.Combine(dir.FullName, $"fixture-{i}.pdf")).ToArray();
            foreach (var path in paths) File.WriteAllText(path, "synthetic input");
            await model.AddDocumentsAsync(paths);
            var main = Read("СБ-7.5");
            var other = Read("СБ-77.5", .16);
            var alt = Alt(main, main, other);
            Assert.NotNull(alt);
            for (int i = 0; i < 2; i++)
            {
                var row = model.Rows[i];
                row.Apply(new(RecognitionStatus.Review, 1, [main], "Ручная проверка.")
                    { SourceHash = RenameService.Hash(row.Source), FittedAlternative = i == 0 ? alt : null });
                row.MergeEligible = true;
                row.SheetNumberText = (i + 1).ToString();
            }
            model.RefreshMergeProposals();
            var first = model.Rows[0];
            var crop = new PageCrop("А4", 210, 297, Area.Full, 2, false);
            first.PageRotations[1] = 2;
            first.PendingPageCrops[1] = crop;
            var proposal = Assert.Single(model.MergeProposals);
            Assert.True(first.HasDesignationAlternative);
            Assert.False(model.Rows[1].HasDesignationAlternative);
            Assert.Contains(other.Designation, first.DesignationAlternativeNote);
            Assert.Contains(other.Name, first.DesignationAlternativeNote);
            Assert.Equal(other.Designation, first.CopyableDesignationAlternative);
            Assert.Equal(main.Designation, first.Designation);
            Assert.Equal(main.Designation, first.Request.Designation);
            Assert.Equal(main.Name, first.DocumentName);
            Assert.Same(main, first.SelectedCandidate);
            Assert.Single(first.Candidates);
            Assert.Same(crop, first.PendingPageCrops[1]);
            Assert.Equal(2, first.PageRotations[1]);
            Assert.Empty(first.PageAlignments);
            Assert.Same(proposal, Assert.Single(model.MergeProposals)); // Reading the copyable string has no side effects.
            Assert.False(first.Confirmed);
            Assert.False(first.NeedsStampReview);
            Assert.False(first.CanInsertStampSuggestion);
            await model.ConfirmIncludedAsync();
            Assert.All(model.Rows, r => Assert.True(r.Confirmed));
            Assert.Equal(main.Designation, first.Request.Designation);
            Assert.False(first.HasDesignationAlternative);
        }
        finally { dir.Delete(recursive: true); }
    }

    [Fact]
    public void StaleEditedMissingOrMultipageAlternativesAreNotDisplayed()
    {
        var row = new DocumentRow("fixture.pdf");
        var main = Read("Р-2");
        var other = Read("Р-22", .12);
        var r = new RecognitionResult(RecognitionStatus.Review, 1, [main], "Проверьте.")
            { SourceHash = "version-a", FittedAlternative = Alt(main, main, other) };
        row.Apply(r);
        Assert.True(row.HasDesignationAlternative);
        row.DocumentName = "Ручное имя";
        Assert.False(row.HasDesignationAlternative);
        row.Apply(r);
        Assert.False(row.ObserveVersion("version-b"));
        Assert.Null(row.CopyableDesignationAlternative);
        row.Apply(r with { PageCount = 2 });
        Assert.False(row.HasDesignationAlternative);
        row.Apply(r with { Status = RecognitionStatus.Missing });
        Assert.False(row.HasDesignationAlternative);
        row.Apply(r with { SourceHash = null });
        Assert.False(row.HasDesignationAlternative);
        row.Apply(r with { Candidates = [main, other] });
        Assert.False(row.HasDesignationAlternative);
        row.Apply(r);
        row.ApplySavedPageEdits(null, null, "saved");
        Assert.False(row.HasDesignationAlternative);
        Assert.Null(row.Result!.FittedAlternative);
    }
}
