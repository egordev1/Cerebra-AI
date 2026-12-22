using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace CerebraWindows
{
    static class Program
    {
        [STAThread]
        static void Main(string[] args)
        {
            if (args.Length == 1 && args[0] == "--self-test") { Environment.ExitCode = SelfTest.Run(); return; }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new ChatWindow());
        }
    }

    public sealed class Credential
    {
        public string Endpoint { get; set; }
        public string Token { get; set; }
        public string ConnectionId { get; set; }
    }
    public sealed class Turn
    {
        public string Question { get; set; }
        public string Answer { get; set; }
        public string ConnectionId { get; set; }
        public string Revision { get; set; }
    }
    public sealed class Conversation
    {
        public string Id { get; set; }
        public string Title { get; set; }
        public List<Turn> Turns { get; set; }
        public Conversation() { Id=Guid.NewGuid().ToString("N"); Title="Новый чат"; Turns=new List<Turn>(); }
        public override string ToString() { return Title; }
    }
    static class Storage
    {
        static readonly string Folder=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"CerebraAI","Windows");
        static readonly string CredentialsPath=Path.Combine(Folder,"connection.dpapi");
        static readonly string HistoryPath=Path.Combine(Folder,"chats.json");
        static readonly byte[] Entropy=Encoding.UTF8.GetBytes("CerebraWindows/Lumina/DPAPI/v1");
        public static JavaScriptSerializer Json() { return new JavaScriptSerializer { MaxJsonLength=2*1024*1024, RecursionLimit=24 }; }
        static void WriteAtomic(string path,byte[] content)
        {
            Directory.CreateDirectory(Folder);
            string tmp=path+"."+Guid.NewGuid().ToString("N")+".tmp";
            try {
                using(var fs=new FileStream(tmp,FileMode.CreateNew,FileAccess.Write,FileShare.None)) {
                    fs.Write(content,0,content.Length);fs.Flush(true);
                }
                if(File.Exists(path))File.Replace(tmp,path,null);else File.Move(tmp,path);
            } finally { if(File.Exists(tmp))File.Delete(tmp); }
        }
        public static bool Configured { get { return File.Exists(CredentialsPath); } }
        public static void SaveCredentials(string endpoint,string token)
        {
            endpoint=OwnClient.NormalizeEndpoint(endpoint);
            if(endpoint==null||!OwnClient.ValidToken(token))throw new ArgumentException("Неверные данные подключения.");
            var credentials=new Credential{Endpoint=endpoint,Token=token,ConnectionId=Guid.NewGuid().ToString("N")};
            byte[] plain=Encoding.UTF8.GetBytes(Json().Serialize(credentials));
            try { WriteAtomic(CredentialsPath,ProtectedData.Protect(plain,Entropy,DataProtectionScope.CurrentUser)); }
            finally { Array.Clear(plain,0,plain.Length); }
        }
        public static Credential LoadCredentials()
        {
            if(!Configured||new FileInfo(CredentialsPath).Length>8192)throw new IOException();
            byte[] enc=File.ReadAllBytes(CredentialsPath),plain=ProtectedData.Unprotect(enc,Entropy,DataProtectionScope.CurrentUser);
            try {
                Credential c=Json().Deserialize<Credential>(Encoding.UTF8.GetString(plain));
                if(c==null||OwnClient.NormalizeEndpoint(c.Endpoint)==null||!OwnClient.ValidToken(c.Token)||String.IsNullOrEmpty(c.ConnectionId))throw new IOException();
                return c;
            } finally { Array.Clear(plain,0,plain.Length); }
        }
        public static void ClearCredentials() { if(File.Exists(CredentialsPath))File.Delete(CredentialsPath); }
        public static List<Conversation> LoadChats()
        {
            if(!File.Exists(HistoryPath))return new List<Conversation>();
            if(new FileInfo(HistoryPath).Length>2*1024*1024)throw new IOException();
            var chats=Json().Deserialize<List<Conversation>>(File.ReadAllText(HistoryPath,Encoding.UTF8));
            if(chats==null)return new List<Conversation>();
            return chats.Where(c=>c!=null&&c.Turns!=null&&c.Id!=null).Take(100).ToList();
        }
        public static void SaveChats(List<Conversation> chats)
        {
            byte[] data=Encoding.UTF8.GetBytes(Json().Serialize(chats));
            if(data.Length>2*1024*1024)throw new IOException("История слишком велика.");
            WriteAtomic(HistoryPath,data);
        }
    }

    sealed class ModelReply { public string Text; public string Revision; public string Finish; }
    sealed class FriendlyException:Exception { public FriendlyException(string text):base(text) {} }
    static class OwnClient
    {
        public const int Limit=128,MaxBodyBytes=16*1024,MaxReplyBytes=128*1024;
        static readonly HttpClient Client=NewClient();
        static HttpClient NewClient()
        {
            ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
            var handler=new HttpClientHandler { AllowAutoRedirect=false,UseCookies=false,AutomaticDecompression=DecompressionMethods.None };
            return new HttpClient(handler){ Timeout=TimeSpan.FromSeconds(110) };
        }
        public static string NormalizeEndpoint(string value)
        {
            if(String.IsNullOrWhiteSpace(value)||value.Length>160)return null;
            var m=Regex.Match(value.Trim(),@"\Ahttps://([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.onrender\.com)(?:/v1/chat|/)?\z",RegexOptions.IgnoreCase|RegexOptions.CultureInvariant);
            return m.Success?"https://"+m.Groups[1].Value.ToLowerInvariant():null;
        }
        public static bool ValidToken(string token) { return token!=null&&Regex.IsMatch(token,@"\A[A-Za-z0-9_.-]{20,512}\z",RegexOptions.CultureInvariant); }
        static int Bytes(string s) { return Encoding.UTF8.GetByteCount(s); }
        public static string MakePayload(Credential c,string q,List<Turn> turns)
        {
            if(!ValidToken(c.Token)||NormalizeEndpoint(c.Endpoint)==null)throw new FriendlyException("Проверь настройки подключения.");
            if(String.IsNullOrWhiteSpace(q))throw new FriendlyException("Введите вопрос.");
            if(q.Contains(c.Token))throw new FriendlyException("Ключ доступа нельзя отправлять в чат. Храни его только в настройках.");
            if(Bytes(q.Trim().ToLowerInvariant())>510)throw new FriendlyException("Вопрос слишком длинный для экспериментальной модели.");
            var messages=new List<Dictionary<string,string>>();
            var prior=new List<Turn>();
            int remaining=512;
            for(int i=turns.Count-1;i>=0&&prior.Count<3;i--) {
                Turn t=turns[i];
                if(t==null||t.ConnectionId!=c.ConnectionId||String.IsNullOrWhiteSpace(t.Question)||String.IsNullOrWhiteSpace(t.Answer))continue;
                string uq=t.Question.Replace(c.Token,"[скрыто]"),ua=t.Answer.Replace(c.Token,"[скрыто]");
                int size=Bytes(uq)+Bytes(ua);if(size>remaining)break;
                prior.Insert(0,new Turn{Question=uq,Answer=ua});remaining-=size;
            }
            foreach(Turn t in prior) {
                messages.Add(new Dictionary<string,string>{{"role","user"},{"content",t.Question}});
                messages.Add(new Dictionary<string,string>{{"role","assistant"},{"content",t.Answer}});
            }
            messages.Add(new Dictionary<string,string>{{"role","user"},{"content",q}});
            string json=Storage.Json().Serialize(new Dictionary<string,object>{{"model","lumina"},{"messages",messages},{"max_tokens",Limit}});
            if(Bytes(json)>MaxBodyBytes)throw new FriendlyException("Диалог слишком длинный.");
            return json;
        }
        static string StatusError(int code)
        {
            if(code==401||code==403)return "Сервер отклонил ключ. Проверь настройки Lumina.";
            if(code==404)return "Сервер Lumina не найден. Проверь адрес подключения.";
            if(code==429)return "Модель занята. Попробуй позже.";
            if(code>=300&&code<400)return "Перенаправление заблокировано для защиты ключа.";
            if(code==400||code==413||code==422)return "Сервер не принял сообщение или модель не сформировала корректный ответ. Попробуй более короткий вопрос.";
            if(code>=500)return "Сервер Lumina недоступен. Возможно, он запускается после паузы.";
            return "Сервер отклонил запрос (HTTP "+code+").";
        }
        public static ModelReply ParseReply(string raw,string secret)
        {
            try {
                var root=(Dictionary<string,object>)Storage.Json().DeserializeObject(raw);
                string model=(string)root["model"],rev=(string)root["revision"];
                if(model!="lumina"||!Regex.IsMatch(rev,@"\A[0-9a-fA-F]{64}\z"))throw new FriendlyException("Сервер вернул неизвестную модель или версию.");
                var choices=(object[])root["choices"];
                if(choices.Length<1)throw new FriendlyException("Сервер не вернул ответ.");
                var choice=(Dictionary<string,object>)choices[0];
                string finish=(string)choice["finish_reason"];
                if(finish=="timeout")throw new FriendlyException("Модель не успела ответить. Попробуй короткий запрос.");
                if(finish!="stop"&&finish!="length")throw new FriendlyException("Сервер не подтвердил завершение генерации.");
                var message=(Dictionary<string,object>)choice["message"];
                if((string)message["role"]!="assistant")throw new FriendlyException("Неизвестная роль ответа.");
                string response=(string)message["content"];
                if(String.IsNullOrWhiteSpace(response))throw new FriendlyException("Модель вернула пустой ответ.");
                return new ModelReply{Text=response.Trim().Replace(secret,"[скрыто]"),Revision=rev,Finish=finish};
            } catch(FriendlyException) { throw; }
              catch(Exception) { throw new FriendlyException("Сервер вернул неизвестный формат ответа."); }
        }
        public static async Task<ModelReply> Ask(Credential c,string q,List<Turn> previous,CancellationToken cancel)
        {
            string json=MakePayload(c,q,previous),endpoint=NormalizeEndpoint(c.Endpoint);
            try {
                using(var request=new HttpRequestMessage(HttpMethod.Post,endpoint+"/v1/chat")){
                    request.Headers.Authorization=new AuthenticationHeaderValue("Bearer",c.Token);
                    request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));
                    request.Content=new StringContent(json,Encoding.UTF8,"application/json");
                    using(var response=await Client.SendAsync(request,HttpCompletionOption.ResponseHeadersRead,cancel).ConfigureAwait(false)) {
                        int code=(int)response.StatusCode;
                        if(code<200||code>=300)throw new FriendlyException(StatusError(code));
                        using(var stream=await response.Content.ReadAsStreamAsync().ConfigureAwait(false))
                        using(var buffer=new MemoryStream()){
                            var bytes=new byte[4096];int n;
                            while((n=await stream.ReadAsync(bytes,0,bytes.Length,cancel).ConfigureAwait(false))>0){
                                if(buffer.Length+n>MaxReplyBytes)throw new FriendlyException("Сервер прислал слишком большой ответ.");
                                buffer.Write(bytes,0,n);
                            }
                            return ParseReply(new UTF8Encoding(false,true).GetString(buffer.ToArray()),c.Token);
                        }
                    }
                }
            } catch(FriendlyException) {throw;}
              catch(OperationCanceledException) {throw;}
              catch(Exception) {throw new FriendlyException("Не удалось связаться с сервером Lumina. Проверь интернет и адрес.");}
        }
    }

    static class Ui
    {
        public static readonly Color Bg=Color.FromArgb(21,22,24),Side=Color.FromArgb(26,27,30),Card=Color.FromArgb(39,42,45),Ink=Color.FromArgb(239,243,243),Muted=Color.FromArgb(162,175,179),Mint=Color.FromArgb(130,234,201);
        public static Font Font(int size,bool bold=false){return new Font("Segoe UI",size,bold?FontStyle.Bold:FontStyle.Regular,GraphicsUnit.Point);}
        public static Button Button(string text,bool primary=false){
            var b=new Button{Text=text,FlatStyle=FlatStyle.Flat,BackColor=primary?Mint:Card,ForeColor=primary?Color.FromArgb(12,35,29):Ink,Font=Font(10,true),Height=40,Cursor=Cursors.Hand,UseVisualStyleBackColor=false};
            b.FlatAppearance.BorderColor=Color.FromArgb(66,72,76);b.FlatAppearance.BorderSize=primary?0:1;return b;
        }
        public static Label Label(string text,int size,bool bold=false,Color? color=null){return new Label{Text=text,Font=Font(size,bold),ForeColor=color??Ink,AutoSize=false,TextAlign=ContentAlignment.MiddleLeft,BackColor=Color.Transparent};}
    }
    sealed class SettingsWindow:Form
    {
        TextBox endpoint,secret;
        public SettingsWindow()
        {
            Text="Настройки Lumina";StartPosition=FormStartPosition.CenterParent;FormBorderStyle=FormBorderStyle.FixedDialog;MaximizeBox=false;MinimizeBox=false;ShowInTaskbar=false;
            AutoScaleMode=AutoScaleMode.Dpi;ClientSize=new Size(570,450);BackColor=Ui.Side;ForeColor=Ui.Ink;
            var title=Ui.Label("Собственная модель · сервер",17,true);title.SetBounds(22,12,520,42);Controls.Add(title);
            var info=Ui.Label("Введи HTTPS-адрес собственного Render-сервера и его ключ. Ключ шифруется Windows DPAPI для текущего пользователя. В запрос отправляется вопрос и до трёх последних успешных пар сообщений того же подключения. Старые чаты другого подключения не отправляются. Модель экспериментальная; сервер должен быть доступен.",10,false,Ui.Muted);
            info.SetBounds(22,65,520,117);Controls.Add(info);
            var hint=Ui.Label("Адрес сервера",10,true);hint.SetBounds(22,190,520,22);Controls.Add(hint);
            endpoint=new TextBox{Font=Ui.Font(12),BackColor=Ui.Card,ForeColor=Ui.Ink,BorderStyle=BorderStyle.FixedSingle,MaxLength=150};endpoint.SetBounds(22,219,520,33);Controls.Add(endpoint);
            if(Storage.Configured)try{endpoint.Text=Storage.LoadCredentials().Endpoint;}catch{}
            var tokenLabel=Ui.Label("Ключ доступа (не показывается)",10,true);tokenLabel.SetBounds(22,265,520,22);Controls.Add(tokenLabel);
            secret=new TextBox{UseSystemPasswordChar=true,Font=Ui.Font(12),BackColor=Ui.Card,ForeColor=Ui.Ink,BorderStyle=BorderStyle.FixedSingle,MaxLength=512};secret.SetBounds(22,293,520,33);Controls.Add(secret);
            var note=Ui.Label("Пример адреса: https://имя.onrender.com\nНе вводи ключ в чат. Повторное сохранение создаёт новое подключение.",9,false,Ui.Muted);note.SetBounds(22,330,520,50);Controls.Add(note);
            var clear=Ui.Button("Забыть ключ");clear.SetBounds(22,396,136,38);clear.Enabled=Storage.Configured;Controls.Add(clear);
            var cancel=Ui.Button("Отмена");cancel.SetBounds(279,396,104,38);cancel.Click+=(s,e)=>Close();Controls.Add(cancel);
            var save=Ui.Button("Сохранить",true);save.SetBounds(392,396,150,38);Controls.Add(save);AcceptButton=save;CancelButton=cancel;
            save.Click+=delegate{
                string ep=OwnClient.NormalizeEndpoint(endpoint.Text),tok=secret.Text.Trim();
                if(ep==null){MessageBox.Show(this,"Нужен адрес https://<сервис>.onrender.com","Проверь адрес");return;}
                if(!OwnClient.ValidToken(tok)){MessageBox.Show(this,"Введи ключ сервера длиной 20–512 символов.","Проверь ключ");return;}
                try { Storage.SaveCredentials(ep,tok);secret.Clear();DialogResult=DialogResult.OK;Close(); }
                catch { MessageBox.Show(this,"Не удалось безопасно сохранить подключение.","Настройки"); }
            };
            clear.Click+=delegate {
                if(MessageBox.Show(this,"Забыть ключ и адрес? История чатов останется.","Удалить подключение",MessageBoxButtons.YesNo)==DialogResult.Yes){
                    try{Storage.ClearCredentials();secret.Clear();DialogResult=DialogResult.OK;Close();}catch{MessageBox.Show(this,"Не удалось удалить подключение.");}
                }
            };
            FormClosed+=delegate{secret.Clear();};
        }
    }

    sealed class ChatWindow:Form
    {
        readonly List<Conversation> chats;
        Conversation current;
        ListBox sidebar;
        RichTextBox transcript;
        TextBox input;
        Label status,chatTitle,tip;
        Button send,stop,settings,newChat,deleteChat,copy;
        CancellationTokenSource pending;
        bool busy,changingSidebar;
        public ChatWindow()
        {
            Text="Cerebra AI · Synthesis Lumina";StartPosition=FormStartPosition.CenterScreen;Size=new Size(1120,760);MinimumSize=new Size(760,560);AutoScaleMode=AutoScaleMode.Dpi;
            BackColor=Ui.Bg;ForeColor=Ui.Ink;Font=Ui.Font(10);
            try{chats=Storage.LoadChats();}catch{chats=new List<Conversation>();}
            if(chats.Count==0)chats.Add(new Conversation());current=chats[0];
            var layout=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=2,RowCount=1,BackColor=Ui.Bg};
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,238));layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));layout.RowStyles.Add(new RowStyle(SizeType.Percent,100));Controls.Add(layout);
            var left=new TableLayoutPanel{Dock=DockStyle.Fill,RowCount=6,ColumnCount=1,Padding=new Padding(14),BackColor=Ui.Side};
            left.RowStyles.Add(new RowStyle(SizeType.Absolute,58));left.RowStyles.Add(new RowStyle(SizeType.Absolute,50));left.RowStyles.Add(new RowStyle(SizeType.Absolute,30));left.RowStyles.Add(new RowStyle(SizeType.Percent,100));left.RowStyles.Add(new RowStyle(SizeType.Absolute,45));left.RowStyles.Add(new RowStyle(SizeType.Absolute,49));
            layout.Controls.Add(left,0,0);
            var brand=Ui.Label("◈  CEREBRA AI",15,true,Ui.Mint);brand.Dock=DockStyle.Fill;left.Controls.Add(brand,0,0);
            newChat=Ui.Button("＋  Новый чат");newChat.Dock=DockStyle.Fill;newChat.Margin=new Padding(0,0,0,8);newChat.Click+=delegate{CreateChat();};left.Controls.Add(newChat,0,1);
            var listHeading=Ui.Label("ДИАЛОГИ",9,true,Ui.Muted);listHeading.Dock=DockStyle.Fill;left.Controls.Add(listHeading,0,2);
            sidebar=new ListBox{Dock=DockStyle.Fill,BackColor=Ui.Side,ForeColor=Ui.Ink,BorderStyle=BorderStyle.None,Font=Ui.Font(10),IntegralHeight=false};
            sidebar.SelectedIndexChanged+=delegate{if(!changingSidebar&&!busy&&sidebar.SelectedItem is Conversation){current=(Conversation)sidebar.SelectedItem;Render(null);}};left.Controls.Add(sidebar,0,3);
            deleteChat=Ui.Button("Удалить текущий чат");deleteChat.Dock=DockStyle.Fill;deleteChat.Margin=new Padding(0,5,0,0);deleteChat.Click+=delegate{
                if(busy)return;if(MessageBox.Show(this,"Удалить текущий локальный диалог?","Удалить чат",MessageBoxButtons.YesNo)!=DialogResult.Yes)return;
                chats.Remove(current);if(chats.Count==0)chats.Add(new Conversation());current=chats[0];Save();RefreshSidebar();Render(null);
            };left.Controls.Add(deleteChat,0,4);
            settings=Ui.Button("⚙  Подключение сервера");settings.Dock=DockStyle.Fill;settings.Click+=delegate{OpenSettings();};left.Controls.Add(settings,0,5);
            var main=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,RowCount=4,Padding=new Padding(24,16,24,16),BackColor=Ui.Bg};
            main.RowStyles.Add(new RowStyle(SizeType.Absolute,76));main.RowStyles.Add(new RowStyle(SizeType.Percent,100));main.RowStyles.Add(new RowStyle(SizeType.Absolute,118));main.RowStyles.Add(new RowStyle(SizeType.Absolute,30));
            var host=new Panel{Dock=DockStyle.Fill,BackColor=Ui.Bg};layout.Controls.Add(host,1,0);main.Dock=DockStyle.None;host.Controls.Add(main);
            Action center=delegate{int width=Math.Min(host.ClientSize.Width,1000);main.SetBounds((host.ClientSize.Width-width)/2,0,width,host.ClientSize.Height);};
            host.Resize+=delegate{center();};center();
            var head=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,RowCount=2};head.RowStyles.Add(new RowStyle(SizeType.Absolute,37));head.RowStyles.Add(new RowStyle(SizeType.Absolute,35));
            chatTitle=Ui.Label("Synthesis Lumina",18,true);chatTitle.Dock=DockStyle.Fill;head.Controls.Add(chatTitle,0,0);
            tip=Ui.Label("Собственная экспериментальная модель · онлайн · ответы могут быть ошибочными",10,false,Ui.Muted);tip.Dock=DockStyle.Fill;head.Controls.Add(tip,0,1);main.Controls.Add(head,0,0);
            transcript=new RichTextBox{Dock=DockStyle.Fill,BackColor=Ui.Bg,ForeColor=Ui.Ink,BorderStyle=BorderStyle.None,ReadOnly=true,Font=Ui.Font(12),DetectUrls=false,HideSelection=false,WordWrap=true,ScrollBars=RichTextBoxScrollBars.Vertical};main.Controls.Add(transcript,0,1);
            var compose=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=2,RowCount=2,BackColor=Ui.Card,Padding=new Padding(9)};compose.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));compose.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,112));compose.RowStyles.Add(new RowStyle(SizeType.Percent,100));compose.RowStyles.Add(new RowStyle(SizeType.Absolute,30));compose.Margin=new Padding(0,8,0,0);main.Controls.Add(compose,0,2);
            input=new TextBox{Dock=DockStyle.Fill,Multiline=true,MaxLength=400,Font=Ui.Font(12),BackColor=Ui.Card,ForeColor=Ui.Ink,BorderStyle=BorderStyle.None,ScrollBars=ScrollBars.Vertical};input.AccessibleName="Вопрос для Lumina";input.KeyDown+=(s,e)=>{if(e.KeyCode==Keys.Enter&&(e.Control||!e.Shift)){e.SuppressKeyPress=true;e.Handled=true;SendQuestion();}};compose.Controls.Add(input,0,0);
            send=Ui.Button("Отправить ↑",true);send.Dock=DockStyle.Fill;send.Click+=delegate{SendQuestion();};compose.Controls.Add(send,1,0);
            copy=Ui.Button("Копировать последний ответ");copy.Dock=DockStyle.Left;copy.Width=228;copy.Font=Ui.Font(9);copy.Click+=delegate{if(current.Turns.Count>0)try{Clipboard.SetText(current.Turns.Last().Answer);status.Text="Ответ скопирован.";}catch{status.Text="Не удалось скопировать.";} };compose.Controls.Add(copy,0,1);
            stop=Ui.Button("Стоп");stop.Dock=DockStyle.Fill;stop.Font=Ui.Font(9);stop.Click+=delegate{if(pending!=null){pending.Cancel();status.Text="Останавливаю запрос…";}};compose.Controls.Add(stop,1,1);
            status=Ui.Label("",9,false,Ui.Muted);status.Dock=DockStyle.Fill;main.Controls.Add(status,0,3);
            RefreshSidebar();Render(null);UpdateState();Shown+=delegate{input.Focus();};
            FormClosing+=delegate{if(pending!=null)pending.Cancel();};
        }
        void Save(){try{Storage.SaveChats(chats);}catch{status.Text="Не удалось сохранить историю на диске.";}}
        void RefreshSidebar(){changingSidebar=true;sidebar.Items.Clear();foreach(var c in chats)sidebar.Items.Add(c);sidebar.SelectedItem=current;changingSidebar=false;}
        void CreateChat(){if(busy)return;if(current.Turns.Count==0){input.Clear();input.Focus();return;}if(chats.Count>=100){status.Text="Удалите один из старых диалогов.";return;}current=new Conversation();chats.Insert(0,current);Save();RefreshSidebar();Render(null);input.Clear();input.Focus();}
        void OpenSettings(){if(busy)return;using(var d=new SettingsWindow()){if(d.ShowDialog(this)==DialogResult.OK){UpdateState();input.Focus();}}}
        void UpdateState(){
            send.Enabled=!busy;stop.Enabled=busy;settings.Enabled=!busy;newChat.Enabled=!busy;deleteChat.Enabled=!busy;sidebar.Enabled=!busy;copy.Enabled=!busy&&current.Turns.Count>0;input.ReadOnly=busy;
            status.Text=busy?"Ожидаю ответ собственной Lumina…":Storage.Configured?"Настройки сохранены · сервер не проверен до первого запроса":"Нет подключения · открой настройки Lumina";
        }
        void TextLine(string text,Color color,int indent,int size,bool bold=false){
            transcript.SelectionStart=transcript.TextLength;transcript.SelectionLength=0;transcript.SelectionColor=color;
            using(Font style=Ui.Font(size,bold)){transcript.SelectionFont=style;transcript.SelectionIndent=indent;transcript.AppendText(text+"\n");}
        }
        void Render(string outgoing){
            transcript.Clear();
            if(current.Turns.Count==0&&outgoing==null){TextLine("\n\nЧем могу помочь?",Ui.Mint,16,21,true);TextLine("Напиши сообщение собственной Lumina.\nМодель работает на подключённом сервере.",Ui.Muted,16,12);return;}
            foreach(Turn t in current.Turns){
                TextLine("Вы",Ui.Muted,26,10,true);TextLine(t.Question+"\n",Ui.Ink,26,12);
                TextLine("◈  Lumina",Ui.Mint,7,10,true);TextLine(t.Answer+"\n",Ui.Ink,7,12);
            }
            if(outgoing!=null){TextLine("Вы",Ui.Muted,26,10,true);TextLine(outgoing+"\n",Ui.Ink,26,12);TextLine("◈  Lumina · ожидаю ответ…",Ui.Mint,7,10,true);}
            transcript.SelectionStart=transcript.TextLength;transcript.ScrollToCaret();
        }
        async void SendQuestion(){
            string q=input.Text.Trim();if(busy||q.Length==0)return;
            if(!Storage.Configured){OpenSettings();return;}
            Credential c;try{c=Storage.LoadCredentials();}catch{status.Text="Не удалось прочитать подключение. Введи ключ снова.";OpenSettings();return;}
            if(q.Contains(c.Token)){status.Text="Ключ доступа нельзя отправлять в чат.";return;}
            var previous=current.Turns.ToList();busy=true;pending=new CancellationTokenSource(TimeSpan.FromSeconds(110));input.Clear();UpdateState();Render(q);
            string failure=null;
            try {
                ModelReply reply=await OwnClient.Ask(c,q,previous,pending.Token);
                if(IsDisposed)return;
                if(current.Turns.Count>=100){current.Turns.RemoveAt(0);}
                current.Turns.Add(new Turn{Question=q,Answer=reply.Text,ConnectionId=c.ConnectionId,Revision=reply.Revision});
                if(current.Title=="Новый чат"){current.Title=q.Replace("\n"," ").Replace("\r"," ");if(current.Title.Length>36)current.Title=current.Title.Substring(0,36)+"…";}
                RefreshSidebar();Save();tip.Text="Собственная экспериментальная Lumina · checkpoint "+reply.Revision.Substring(0,12)+(reply.Finish=="length"?" · лимит длины":"");
            }catch(FriendlyException e){failure=e.Message;}
             catch(OperationCanceledException){failure="Ожидание остановлено или истекло. Запрос автоматически не повторяется.";}
             catch{failure="Не удалось получить ответ Lumina.";}
            finally{
                if(pending!=null){pending.Dispose();pending=null;}busy=false;
                if(!IsDisposed){if(failure!=null)input.Text=q;Render(null);UpdateState();if(failure!=null)status.Text=failure;input.Focus();}
            }
        }
    }
    static class SelfTest
    {
        public static int Run()
        {
            try {
                string ep=OwnClient.NormalizeEndpoint("https://DEMO-TEST.onrender.com/v1/chat");
                if(ep!="https://demo-test.onrender.com")return 1;
                foreach(string bad in new[]{"http://x.onrender.com","https://x.onrender.com.evil.example","https://x.onrender.com@evil.example","https://a.b.onrender.com","https://x.onrender.com:443","https://x.onrender.com/a","https://x.onrender.com?foo=1"})if(OwnClient.NormalizeEndpoint(bad)!=null)return 2;
                string token="synthetic-ui-test-token-12345";var c=new Credential{Endpoint=ep,Token=token,ConnectionId="new"};
                string payload=OwnClient.MakePayload(c,"Привет",new List<Turn>{new Turn{Question="Чужой чат",Answer="Старый",ConnectionId="old"},new Turn{Question="Пример",Answer="Ответ",ConnectionId="new"}});
                if(payload.Contains("Чужой чат")||payload.Contains(token)||!payload.Contains("Пример"))return 3;
                try{OwnClient.MakePayload(c,token,new List<Turn>());return 4;}catch(FriendlyException){}
                string raw="{\"model\":\"lumina\",\"revision\":\""+new string('a',64)+"\",\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"Привет\"},\"finish_reason\":\"stop\"}]}";
                if(OwnClient.ParseReply(raw,token).Text!="Привет")return 5;
                try{OwnClient.ParseReply(raw.Replace("lumina","qwen"),token);return 6;}catch(FriendlyException){}
                // Test encryption locally without application credential persistence.
                byte[] original=Encoding.UTF8.GetBytes("ephemeral-test-value"),encoded=ProtectedData.Protect(original,null,DataProtectionScope.CurrentUser),decoded=ProtectedData.Unprotect(encoded,null,DataProtectionScope.CurrentUser);
                if(!original.SequenceEqual(decoded)||original.SequenceEqual(encoded))return 7;
                return 0;
            }catch{return 8;}
        }
    }
}
