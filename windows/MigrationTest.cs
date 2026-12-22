// CI ONLY. Compiled into a separate test exe with a temp-only Storage folder.
// Never included in the distributable Cerebra.exe.
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace CerebraWindows
{
    internal static class MigrationTest
    {
        internal static readonly string TempFolder=Path.Combine(Path.GetTempPath(),"CerebraAI-MigrationTest-"+Guid.NewGuid().ToString("N"));
        const string Endpoint="https://cerebra-migration-test.onrender.com";
        const string Token="synthetic-v01-migration-token-only-1234567890";
        const string ConnectionId="11111111111111111111111111111111";
        const string OlderConnection="22222222222222222222222222222222";
        const string Revision="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        static readonly string CredentialFile=Path.Combine(TempFolder,"connection.dpapi");
        static readonly string HistoryFile=Path.Combine(TempFolder,"chats.json");
        static readonly byte[] Entropy=Encoding.UTF8.GetBytes("CerebraWindows/Lumina/DPAPI/v1");

        [STAThread]
        public static int Main(string[] args)
        {
            bool ownsFolder=false;
            try {
                // Refuse to use any pre-existing directory; checked again against
                // the test fixture prefix before deletion in finally.
                if(Directory.Exists(TempFolder))throw new IOException("Fixture directory already exists");
                Directory.CreateDirectory(TempFolder);ownsFolder=true;
                if(args.Length==2&&args[0]=="--preview") {
                    CaptureEmptyPreview(args[1]);
                    Console.WriteLine("OFFSCREEN_PREVIEW_PASSED");
                    return 0;
                }
                if(args.Length!=0)return 9;
                VerifyMigration();
                Console.WriteLine("V01_DPAPI_AND_CHAT_MIGRATION_PASSED");
                return 0;
            } catch(Exception e) {
                // Only test-local error type; no real user data/credential logs.
                Console.Error.WriteLine("Migration/preview test failed: "+e.GetType().Name);
                return 1;
            } finally {
                string prefix=Path.Combine(Path.GetTempPath(),"CerebraAI-MigrationTest-");
                if(ownsFolder&&TempFolder.StartsWith(prefix,StringComparison.OrdinalIgnoreCase)&&Directory.Exists(TempFolder)) {
                    try {Directory.Delete(TempFolder,true);} catch {}
                }
            }
        }
        static void Check(bool ok)
        {
            if(!ok)throw new InvalidOperationException("V0.1 persistence contract mismatch");
        }
        static void VerifyMigration()
        {
            // Independent v0.1 fixture writer: exact old JSON field names,
            // entropy, current-user DPAPI scope, paths and UTF-8 bytes.
            var json=new JavaScriptSerializer{MaxJsonLength=2*1024*1024,RecursionLimit=24};
            byte[] plain=Encoding.UTF8.GetBytes(json.Serialize(new {
                Endpoint=Endpoint,Token=Token,ConnectionId=ConnectionId
            }));
            byte[] enc;
            try {enc=ProtectedData.Protect(plain,Entropy,DataProtectionScope.CurrentUser);}
            finally {Array.Clear(plain,0,plain.Length);}
            File.WriteAllBytes(CredentialFile,enc);
            var history=new [] {
                new {Id="old-v01-chat",Title="Старый диалог",Turns=new [] {
                    new {Question="Старый вопрос",Answer="Старый ответ",ConnectionId=ConnectionId,Revision=Revision},
                    new {Question="Другой вопрос",Answer="Другой ответ",ConnectionId=OlderConnection,Revision=Revision}
                }}
            };
            byte[] historyBytes=Encoding.UTF8.GetBytes(json.Serialize(history));
            File.WriteAllBytes(HistoryFile,historyBytes);
            Check(Storage.Configured);

            // Actual v0.2 Storage code, with only its Folder value redirected
            // by the CI compiler's temporary source copy.
            Credential c=Storage.LoadCredentials();
            Check(c.Endpoint==Endpoint&&c.Token==Token&&c.ConnectionId==ConnectionId);
            var chats=Storage.LoadChats();
            Check(chats.Count==1&&chats[0].Id=="old-v01-chat"&&chats[0].Title=="Старый диалог"&&chats[0].Turns.Count==2);
            Check(chats[0].Turns[0].ConnectionId==ConnectionId&&chats[0].Turns[0].Question=="Старый вопрос"&&
                chats[0].Turns[0].Answer=="Старый ответ"&&chats[0].Turns[0].Revision==Revision);
            Check(chats[0].Turns[1].ConnectionId==OlderConnection);
            string payload=OwnClient.MakePayload(c,"Новый вопрос",chats[0].Turns);
            Check(payload.Contains("Старый вопрос")&&payload.Contains("Старый ответ")&&payload.Contains("Новый вопрос")&&
                !payload.Contains("Другой вопрос")&&!payload.Contains(Token));
            // Reading after replacement must not rewrite encrypted token or history.
            Check(File.ReadAllBytes(CredentialFile).SequenceEqual(enc));
            Check(File.ReadAllBytes(HistoryFile).SequenceEqual(historyBytes));
            Check(Directory.GetFiles(TempFolder).Length==2);
        }
        static void CaptureEmptyPreview(string output)
        {
            Check(!Storage.Configured&&Storage.LoadChats().Count==0);
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            using(var form=new ChatWindow()) {
                form.StartPosition=FormStartPosition.Manual;
                form.Location=new Point(20,20);
                form.Size=new Size(1120,760);
                form.Show();
                Application.DoEvents();
                form.PerformLayout();
                Application.DoEvents();
                using(var bitmap=new Bitmap(form.Width,form.Height)) {
                    form.DrawToBitmap(bitmap,new Rectangle(0,0,bitmap.Width,bitmap.Height));
                    var colors=new System.Collections.Generic.HashSet<int>();
                    for(int y=0;y<bitmap.Height;y+=12)for(int x=0;x<bitmap.Width;x+=12)colors.Add(bitmap.GetPixel(x,y).ToArgb());
                    Check(colors.Count>=8);
                    bitmap.Save(output,ImageFormat.Png);
                }
                form.Close();
            }
            Check(new FileInfo(output).Length>=10000);
        }
    }
}
