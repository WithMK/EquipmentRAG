// Synthetic retrieval fixture. No hardware interface.
namespace Synthetic;
public class Transfer
{
    public string CheckTransfer(int elapsedMs, bool received)
    {
        // 이송 완료 지연
        return !received && elapsedMs > 920 ? "E-312" : "";
    }
}
