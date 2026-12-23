namespace DrawingRenamer.Tests;

public sealed class CandidateCopyTests
{
    private static readonly FieldRegions Cells = new(new(.20, .30, .30, .08), new(.20, .45, .35, .14),
        new(.14, .23, .70, .42));
    private static Candidate Read(string d, string n, int page, int turn) => new(d, n, page, turn, Cells, "OCR", .71)
    {
        OcrDesignationReading = DesignationReading.FromOcr(d, .94, .94),
        NameOcrConfidence = .71, DesignationFromOcr = true
    };
    private static RecognitionResult Result(params Candidate[] candidates) => new(RecognitionStatus.Review,
        candidates.Max(c => c.Page), candidates, "Выберите вариант.") { SourceHash = "fingerprint" };

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(5)]
    public void EveryExistingCompletePairIsAvailableWithoutSelectingReorderingOrEditingIt(int count)
    {
        var variants = Enumerable.Range(1, count).Select(i => Read(i == 1 ? "А" : $"Р-0{i}", i == 1 ? "А" : $"Опора {i}", i, i%4)).ToArray();
        // Keep a document-type-only name intact when copying the source graph, even if a filename would drop it.
        variants[^1] = variants[^1] with { Name = "Сборочный чертеж" };
        var snapshot = Result(variants);
        var row = new DocumentRow("synthetic.pdf");
        row.Apply(snapshot);
        var crop = new PageCrop("А4", 210, 297, Area.Full, 3, false);
        row.PendingPageCrops[1] = crop;
        row.PageRotations[1] = 3;
        var diagnostic = row.Diagnostic;
        Assert.True(row.HasCandidateCopyMenu);
        foreach (var c in variants)
        {
            Assert.Equal(c.Designation, row.GetCandidateCopyText(snapshot, c, CandidateCopyField.Designation));
            Assert.Equal(c.Name, row.GetCandidateCopyText(snapshot, c, CandidateCopyField.Name));
            Assert.Equal(c.Designation + Environment.NewLine + c.Name, row.GetCandidateCopyText(snapshot, c, CandidateCopyField.Both));
        }
        Assert.Same(variants, row.Candidates);
        Assert.Null(row.SelectedCandidate);
        Assert.Empty(row.Designation);
        Assert.Empty(row.DocumentName);
        Assert.Empty(row.NewName);
        Assert.False(row.Confirmed);
        Assert.False(row.NeedsStampReview);
        Assert.False(row.MergeEligible);
        Assert.Equal("Проверить", row.Status);
        Assert.Equal(diagnostic, row.Diagnostic);
        Assert.Equal(3, row.PageRotations[1]);
        Assert.Same(crop, row.PendingPageCrops[1]);
        Assert.Empty(row.PageAlignments);
        Assert.Empty(row.SheetNumberText);
    }

    [Fact]
    public void ObsoleteMenuAndForeignObjectsCannotSupplyTextAndOriginalPickerStillWorks()
    {
        var first = Read("A", "A", 1, 0);
        var later = Read("123", "7", 2, 1);
        var row = new DocumentRow("synthetic.pdf");
        var old = Result(first, later);
        row.Apply(old);
        Assert.Null(row.GetCandidateCopyText(old, first with { }, CandidateCopyField.Both));
        Assert.Null(row.GetCandidateCopyText(old, first, (CandidateCopyField)99));
        var refreshed = old with { Diagnostic = "Перечитано." };
        row.Apply(refreshed);
        Assert.Null(row.GetCandidateCopyText(old, first, CandidateCopyField.Designation));
        row.Use(later);
        Assert.Same(later, row.SelectedCandidate);
        Assert.Equal(1, row.PageRotations[2]); // Original explicit geometry selection remains available.
        var request = row.Request;
        Assert.Equal("A", row.GetCandidateCopyText(refreshed, first, CandidateCopyField.Designation));
        Assert.Equal(later.Designation, row.Designation);
        Assert.Equal(request.Designation, row.Request.Designation);
        Assert.Equal(request.Name, row.Request.Name);
        Assert.Equal(later.Turn, row.PageRotations[2]);
        row.DocumentName = "Ручной ввод";
        _ = row.GetCandidateCopyText(refreshed, first, CandidateCopyField.Name);
        Assert.Equal("Ручной ввод", row.DocumentName);
        row.InvalidateVersion("changed");
        Assert.False(row.HasCandidateCopyMenu);
        Assert.Null(row.GetCandidateCopyText(refreshed, first, CandidateCopyField.Name));
    }

    [Fact]
    public void MissingCellsInvisibleCharactersAndUnavailableConfidenceAreNotShownAsValidCopyData()
    {
        var a = Read("AB.COVER", "HOUSING", 1, 0) with { OcrDesignationReading = null };
        var b = Read("A", "A", 2, 0);
        var row = new DocumentRow("synthetic.pdf");
        var snapshot = Result(a,b,b with { Name = "" }, b with { Designation = "X\u202e12" }, b with { Name = "X\nY" });
        row.Apply(snapshot);
        Assert.True(row.HasCandidateCopyMenu);
        foreach (var c in snapshot.Candidates.Skip(2)) Assert.Null(row.GetCandidateCopyText(snapshot, c, CandidateCopyField.Both));
        var evidence = DocumentRow.CandidateCopyEvidence(a);
        Assert.Contains("Обозначение: без оценки OCR", evidence);
        Assert.Contains("Наименование: OCR ", evidence);
        Assert.DoesNotContain("100", DocumentRow.CandidateCopyEvidence(a with { NameOcrConfidence = double.NaN }));
        row.Apply(Result(a, a with { Page = 2 }));
        Assert.False(row.HasCandidateCopyMenu);
        Assert.Equal(2, row.Candidates.Count);
        row.Apply(Result(a,b with { Name = "" }));
        Assert.False(row.HasCandidateCopyMenu);
        row.Apply(snapshot with { SourceHash = null });
        Assert.False(row.HasCandidateCopyMenu);
        row.Apply(snapshot with { Status = RecognitionStatus.Error });
        Assert.False(row.HasCandidateCopyMenu);
        row.Apply(Result(a));
        Assert.False(row.HasCandidateCopyMenu);
    }

    [Fact]
    public async Task CopyDoesNotDisturbSinglePageMergeOrExistingBulkConfirmationAfterManualChoice()
    {
        var dir = Directory.CreateTempSubdirectory("copy-groups-");
        try
        {
            var model = new MainViewModel(Path.Combine(dir.FullName, "settings.json"));
            var paths = Enumerable.Range(1,2).Select(i => Path.Combine(dir.FullName,$"synthetic-{i}.pdf")).ToArray();
            foreach (var p in paths) File.WriteAllText(p, "fixture");
            await model.AddDocumentsAsync(paths);
            var original = Read("A", "A", 1, 0);
            var other = Read("AB.COVER", "HOUSING", 1, 1);
            for (var i = 0; i < 2; i++)
            {
                var row = model.Rows[i];
                row.Apply(Result(original,other) with { SourceHash = RenameService.Hash(row.Source) });
                row.Use(original); // Reviewer made a real manual selection; merely copying another should not undo it.
                row.MergeEligible = true;
                row.SheetNumberText = (i+1).ToString();
            }
            model.RefreshMergeProposals();
            var group = Assert.Single(model.MergeProposals);
            var first = model.Rows[0];
            Assert.Equal(other.Designation, first.GetCandidateCopyText(first.Result!, other, CandidateCopyField.Designation));
            model.RefreshMergeProposals();
            Assert.Equal(group.Key, Assert.Single(model.MergeProposals).Key);
            Assert.Equal(original.Designation, first.Request.Designation);
            Assert.False(first.NeedsStampReview);
            await model.ConfirmIncludedAsync();
            Assert.All(model.Rows, r => Assert.True(r.Confirmed));
            Assert.Same(original, first.SelectedCandidate);
        }
        finally { dir.Delete(recursive: true); }
    }
}
