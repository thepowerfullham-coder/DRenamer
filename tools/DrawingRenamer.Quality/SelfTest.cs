using DrawingRenamer;
namespace Quality;
internal static class SelfTest
{
    public static void Run()
    {
        static void Is(bool value) { if(!value) throw new InvalidOperationException("metric fixture"); }
        foreach(var pair in new[]{("О","0"),("В","8"),("З","3"),("Б","6"),("С","C"),("Р","P"),("Н","H"),("И","N"),("I","1"),("1","l")})
            Is(Measures.Score(pair.Item1,pair.Item2) is {Exact:false,CharacterErrors:1});
        Is(Measures.Score("AB 12","AB13") is { CharacterErrors:2, WordErrors:2,ReferenceWords:2 });
        Is(Measures.Score("AB","A") is { CharacterErrors:1 });
        Is(Measures.Score("A","AB") is { CharacterErrors:1 });
        Is(Measures.Score("ABC","") is { CharacterErrors:3, ReferenceCharacters:3 });
        Is(Measures.Score("🔩","X") is { CharacterErrors:1, ReferenceCharacters:1 });
        Is(Measures.Score(null,"X") is null); Is(Measures.Score("","") is {Exact:true,ReferenceWords:0});
        Is(Measures.Rate(1,0) is null && Measures.Percentile([1,2,3,4],.5)==2 && Measures.Percentile([1,2,3,4],.95)==4);
        Is(Measures.IoU(Area.Full,null)==0 && Measures.IoU(null,Area.Full) is null && Measures.IoU(Area.Full,Area.Full)==1);
        Is(Measures.ComparableModes("baseline","adaptive"));
        Is(Measures.ComparableModes("adaptive","adaptive-symbols"));
        Is(!Measures.ComparableModes("baseline","adaptive-symbols"));
        Is(!Measures.ComparableModes("adaptive-symbols","adaptive"));
        Is(!Measures.ComparableModes("adaptive-symbols","adaptive-symbols"));
        // A filename may suggest a homologous-looking character, not certify what the pixels say.
        const string filenameLabel = "AB.О8.001";
        const string visuallyVerified = "АВ.08.001";
        Is(Measures.Score(filenameLabel,visuallyVerified) is {Exact:false,CharacterErrors:3});
        Is(Measures.Score(visuallyVerified,visuallyVerified) is {Exact:true,CharacterErrors:0});

        using var output = new StringWriter();
        var progress = new RunProgress(output);
        progress.Begin(RunProgress.Stage.Cold,4);
        for (int i=0;i<4;i++) progress.Complete(9000);
        Is(output.ToString().Contains("phase=cold state=pass-complete pass=1/1 finished=4/4 errors=0 remaining=0"));
        output.GetStringBuilder().Clear();
        progress.Begin(RunProgress.Stage.Warm,4,1,2);
        Is(output.ToString().Contains("finished=0/4 errors=0 remaining=8") && output.ToString().Contains("eta_s=unknown"));
        for (int i=0;i<4;i++) progress.Complete(250,error:i==2);
        Is(output.ToString().Contains("state=pass-complete pass=1/2 finished=4/4 errors=1 remaining=4")
            && output.ToString().Contains("eta_s=1"));
        output.GetStringBuilder().Clear();
        progress.Begin(RunProgress.Stage.Warm,4,2,2);
        Is(output.ToString().Contains("pass=2/2 finished=0/4 errors=1 remaining=4") && output.ToString().Contains("eta_s=1"));
        output.GetStringBuilder().Clear();
        progress.Stop(cancelled:false);
        Is(output.ToString().Contains("state=failed") && output.ToString().Contains("eta_s=unknown"));
        output.GetStringBuilder().Clear();
        progress.Stop(cancelled:true);
        Is(output.ToString().Contains("state=cancelled") && output.ToString().Contains("eta_s=unknown"));
    }
}