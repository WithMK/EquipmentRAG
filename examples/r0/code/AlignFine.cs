// Synthetic retrieval fixture. No hardware interface.
namespace Synthetic;
public class AlignFine
{
    public string CheckFineAlign(int elapsedMs, bool received)
    {
        // 미세 정렬 응답 지연
        return !received && elapsedMs > 700 ? "E-0240" : "";
    }
}
