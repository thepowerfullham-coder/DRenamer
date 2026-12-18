namespace DrawingRenamer.Tests;

public sealed class AdaptiveSymbolPolicyTests
{
    [Fact]
    public void FadedRescueRequiresObservedTokenEvidenceButNeverCompletesACompetingRawCode()
    {
        const string raw = "АБ.081";
        var complete = new OcrReading(raw,.93,.91,raw,new OcrTokenEvidence(raw.Length,0,.7,false));
        var weak = complete with { Tokens=new OcrTokenEvidence(raw.Length,1,.08,false) };
        var unavailable = complete with { Tokens=null };

        var same = AdaptiveFieldRecovery.Decide(OcrReading.Empty,complete,complete,true,RecoveryAlphabet.Bilingual,requireTokens:true);
        Assert.Equal(RecoveryDecision.Recovered,same.Decision);
        Assert.Equal(raw,same.Reading.Raw);
        Assert.Equal(.93,same.Reading.Confidence);
        Assert.Equal(.91,same.Reading.Score);
        foreach (var uncertain in new[]{weak,unavailable})
        {
            var abstain = AdaptiveFieldRecovery.Decide(OcrReading.Empty,complete,uncertain,true,RecoveryAlphabet.Bilingual,requireTokens:true);
            Assert.Equal(RecoveryDecision.TokenUncertain,abstain.Decision);
            Assert.Equal(OcrReading.Empty,abstain.Reading);
        }

        // A highly scored, masked equivalent still conflicts with already observed raw.
        var existing = new OcrReading(raw,.44,.40,"АБ.О81",weak.Tokens);
        var conflict = AdaptiveFieldRecovery.Decide(existing,complete,complete,true,RecoveryAlphabet.Bilingual,requireTokens:true);
        Assert.Equal(RecoveryDecision.Conflict,conflict.Decision);
        Assert.Equal(existing,conflict.Reading);

        var legacy = AdaptiveFieldRecovery.Decide(OcrReading.Empty,unavailable,unavailable,true,RecoveryAlphabet.Bilingual);
        Assert.Equal(RecoveryDecision.Recovered,legacy.Decision);
    }

    [Fact]
    public void AnUnrecognizedVisibleLineMakesTheWholeFieldEvidenceIncomplete()
    {
        var e = new CtcFrameEvidence(1,1,.98f,0,"",.01f);
        var digit = new CtcToken("1",1,2,e,e,null);
        var clean = new OcrLineReading("1",.98,[digit]);
        var blank = new OcrLineReading("",0);
        var partial = OcrTokenEvidence.Collect([clean,blank]);
        Assert.Equal(1,partial.Count);
        Assert.Equal(0,partial.Weak);
        Assert.True(partial.Incomplete);
        Assert.True(partial.Uncertain);
        Assert.Null(partial.Source);
    }

    [Fact]
    public void StrongNameCannotClearUncertaintyOfExistingDesignationOrPromoteAnOcrCandidate()
    {
        var existing = new Candidate("ТТ.222 СВ","Неполное имя",1,0,new(Area.Full,Area.Full),"OCR") {
            DesignationFromOcr=true, DesignationTokenUncertain=true, DesignationConfidence=.45,
            DesignationScore=.40, NameConfidence=.55, NameOcrScore=.53
        };
        var other = existing with {
            Designation="ДРУГОЙ.001", DesignationTokenUncertain=false, DesignationConfidence=.99,
            DesignationScore=.99, Name="Сборочный чертеж", NameConfidence=.99, NameOcrScore=.99
        };
        var merged = DrawingAnalyzer.WithEvidence(existing,other,name:true,adaptive:true);
        Assert.Equal(existing.Designation,merged.Designation);
        Assert.Equal(other.Name,merged.Name);
        Assert.Equal(.45,merged.OcrConfidence);
        Assert.True(merged.AdaptiveTokenReview);
        Assert.False(merged.Verified);
        // A warning must not add another substitution or change the legacy suggestion.
        Assert.Equal(DrawingAnalyzer.CorrectAssemblySuffix(merged with { DesignationTokenUncertain=false }).Designation,
            DrawingAnalyzer.CorrectAssemblySuffix(merged).Designation);
        var row = new DocumentRow("synthetic-nonexistent.pdf");
        row.Use(merged);
        Assert.False(row.Confirmed);
        Assert.Contains("сомнительные",row.Diagnostic);
    }
}
