using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Runtime.InteropServices;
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
        public static readonly Color Bg=Color.FromArgb(22,24,27),Side=Color.FromArgb(17,19,21),Card=Color.FromArgb(35,39,42),Hover=Color.FromArgb(42,48,50),Border=Color.FromArgb(51,58,60),Ink=Color.FromArgb(236,241,241),Muted=Color.FromArgb(154,169,170),Mint=Color.FromArgb(130,234,201),UserBubble=Color.FromArgb(42,47,50);
        static readonly Dictionary<string,Font> Fonts=new Dictionary<string,Font>();
        public static Font Font(int size,bool bold=false){string key=size+":"+bold;Font f;if(!Fonts.TryGetValue(key,out f)){f=new Font("Segoe UI",size,bold?FontStyle.Bold:FontStyle.Regular,GraphicsUnit.Point);Fonts.Add(key,f);}return f;}
        public static GraphicsPath Round(Rectangle rect,int radius){
            int d=Math.Max(2,Math.Min(radius*2,Math.Min(rect.Width,rect.Height)));
            var p=new GraphicsPath();p.AddArc(rect.Left,rect.Top,d,d,180,90);p.AddArc(rect.Right-d,rect.Top,d,d,270,90);p.AddArc(rect.Right-d,rect.Bottom-d,d,d,0,90);p.AddArc(rect.Left,rect.Bottom-d,d,d,90,90);p.CloseFigure();return p;
        }
        public static Button Button(string text,bool primary=false){return new ModernButton(text,primary);}
        public static Label Label(string text,int size,bool bold=false,Color? color=null){return new Label{Text=text,Font=Font(size,bold),ForeColor=color??Ink,AutoSize=false,TextAlign=ContentAlignment.MiddleLeft,BackColor=Color.Transparent};}
    }
    sealed class ModernButton:Button
    {
        readonly bool primary;
        bool hover,pressed;
        public bool Quiet {get;set;}
        public bool AlignLeft {get;set;}
        public int Radius {get;set;}
        public ModernButton(string text,bool primaryStyle){
            primary=primaryStyle;Text=text;FlatStyle=FlatStyle.Flat;FlatAppearance.BorderSize=0;UseVisualStyleBackColor=false;
            BackColor=Ui.Card;ForeColor=primary?Color.FromArgb(14,32,28):Ui.Ink;Font=Ui.Font(10);Height=38;Cursor=Cursors.Hand;Radius=12;
            SetStyle(ControlStyles.UserPaint|ControlStyles.AllPaintingInWmPaint|ControlStyles.OptimizedDoubleBuffer,true);
        }
        protected override void OnPaint(PaintEventArgs e){
            var g=e.Graphics;g.SmoothingMode=SmoothingMode.AntiAlias;Color surface=Parent==null?Ui.Bg:Parent.BackColor;g.Clear(surface);
            if(Width<3||Height<3)return;
            Color fill=primary?(Enabled?(pressed?Color.FromArgb(98,197,166):hover?Color.FromArgb(164,246,218):Ui.Mint):Ui.Card):
                (hover||pressed?Ui.Hover:Quiet?surface:Ui.Card);
            using(var path=Ui.Round(new Rectangle(1,1,Width-2,Height-2),Radius))
            using(var brush=new SolidBrush(fill)){
                g.FillPath(brush,path);
                if(Focused&&ShowFocusCues){using(var pen=new Pen(Ui.Mint)){pen.DashStyle=DashStyle.Dot;g.DrawPath(pen,path);}}
            }
            Color ink=Enabled?(primary?Color.FromArgb(14,32,28):ForeColor):Ui.Muted;
            var flags=TextFormatFlags.VerticalCenter|TextFormatFlags.EndEllipsis|TextFormatFlags.NoPrefix|TextFormatFlags.SingleLine|(AlignLeft?TextFormatFlags.Left:TextFormatFlags.HorizontalCenter);
            TextRenderer.DrawText(g,Text,Font,new Rectangle(AlignLeft?12:3,2,Math.Max(1,Width-(AlignLeft?20:6)),Math.Max(1,Height-4)),ink,flags);
        }
        protected override void OnMouseEnter(EventArgs e){hover=true;Invalidate();base.OnMouseEnter(e);}
        protected override void OnMouseLeave(EventArgs e){hover=false;pressed=false;Invalidate();base.OnMouseLeave(e);}
        protected override void OnMouseDown(MouseEventArgs e){pressed=true;Invalidate();base.OnMouseDown(e);}
        protected override void OnMouseUp(MouseEventArgs e){pressed=false;Invalidate();base.OnMouseUp(e);}
        protected override void OnEnabledChanged(EventArgs e){Invalidate();base.OnEnabledChanged(e);}
        protected override void OnGotFocus(EventArgs e){Invalidate();base.OnGotFocus(e);}
        protected override void OnLostFocus(EventArgs e){Invalidate();base.OnLostFocus(e);}
    }
    sealed class RoundedPanel:Panel
    {
        public int Radius=18;
        public Color Outline=Color.Transparent;
        public RoundedPanel(){DoubleBuffered=true;ResizeRedraw=true;}
        protected override void OnPaintBackground(PaintEventArgs e){
            var g=e.Graphics;g.SmoothingMode=SmoothingMode.AntiAlias;g.Clear(Parent==null?Ui.Bg:Parent.BackColor);
            if(Width<3||Height<3)return;
            using(var path=Ui.Round(new Rectangle(1,1,Width-2,Height-2),Radius))
            using(var b=new SolidBrush(BackColor)){g.FillPath(b,path);if(Outline.A!=0)using(var pen=new Pen(Outline))g.DrawPath(pen,path);}
        }
    }
    sealed class LogoMark:Control
    {
        public LogoMark(){SetStyle(ControlStyles.UserPaint|ControlStyles.AllPaintingInWmPaint|ControlStyles.OptimizedDoubleBuffer|ControlStyles.SupportsTransparentBackColor,true);BackColor=Color.Transparent;}
        protected override void OnPaint(PaintEventArgs e){
            base.OnPaint(e);var g=e.Graphics;g.SmoothingMode=SmoothingMode.AntiAlias;
            int side=Math.Min(Width,Height)-5,x=(Width-side)/2,y=(Height-side)/2;if(side<12)return;
            using(var pen=new Pen(Ui.Mint,Math.Max(2,side/9f))){pen.StartCap=LineCap.Round;pen.EndCap=LineCap.Round;
                g.DrawArc(pen,x+3,y+3,side-6,side-6,45,272);
                g.DrawLine(pen,x+side*0.52f,y+side*0.17f,x+side*0.77f,y+side*0.17f);
            }
            using(var brush=new SolidBrush(Ui.Mint)){float cx=x+side/2f,cy=y+side/2f,r=side*0.11f;g.FillPolygon(brush,new[]{new PointF(cx,cy-r),new PointF(cx+r,cy),new PointF(cx,cy+r),new PointF(cx-r,cy)});}
        }
    }
    sealed class MessageRow:Panel
    {
        readonly bool user;
        readonly string message;
        readonly RoundedPanel bubble;
        readonly RichTextBox text;
        readonly Label author;
        readonly LogoMark logo;
        readonly ModernButton copyButton;
        public event Action<string> CopyRequested;
        public MessageRow(string value,bool isUser,bool waiting=false){
            user=isUser;message=value??"";BackColor=Ui.Bg;Margin=new Padding(0,0,0,12);DoubleBuffered=true;
            bubble=new RoundedPanel{BackColor=user?Ui.UserBubble:Ui.Bg,Radius=19};Controls.Add(bubble);
            text=new RichTextBox{ReadOnly=true,BackColor=bubble.BackColor,ForeColor=waiting?Ui.Muted:Ui.Ink,Text=message,Font=Ui.Font(12),BorderStyle=BorderStyle.None,DetectUrls=false,ScrollBars=RichTextBoxScrollBars.None,WordWrap=true,TabStop=false};bubble.Controls.Add(text);
            if(!user){
                logo=new LogoMark();Controls.Add(logo);
                author=Ui.Label("Lumina",11,true);Controls.Add(author);
                if(!waiting){copyButton=new ModernButton("Копировать",false){Quiet=true,AlignLeft=true,Font=Ui.Font(9),ForeColor=Ui.Muted,Radius=8};copyButton.Click+=delegate{if(CopyRequested!=null)CopyRequested(message);};Controls.Add(copyButton);}
            }
        }
        public void SetWidth(int available){
            Width=Math.Max(100,available);
            int header=user?0:34;
            int maxBubble=user?Math.Max(128,(int)(Width*0.78)):Math.Max(100,Width-42);
            int innerMax=Math.Max(64,maxBubble-(user?30:8));
            var flags=TextFormatFlags.WordBreak|TextFormatFlags.TextBoxControl|TextFormatFlags.NoPrefix;
            Size measured=TextRenderer.MeasureText(message.Length==0?" ":message,text.Font,new Size(innerMax,100000),flags);
            int boxWidth=user?Math.Max(85,Math.Min(maxBubble,measured.Width+30)):maxBubble;
            int innerWidth=Math.Max(40,boxWidth-(user?30:8));
            measured=TextRenderer.MeasureText(message.Length==0?" ":message,text.Font,new Size(innerWidth,100000),flags);
            int textHeight=Math.Max(text.Font.Height+7,measured.Height+10);
            int boxHeight=textHeight+(user?22:0);
            bubble.SetBounds(user?Width-boxWidth-2:40,header,boxWidth,boxHeight);
            text.SetBounds(user?15:3,user?10:1,innerWidth,textHeight);
            if(!user){logo.SetBounds(2,0,30,30);author.SetBounds(40,0,Width-40,33);if(copyButton!=null)copyButton.SetBounds(35,header+boxHeight+2,112,25);}
            Height=header+boxHeight+(copyButton!=null?29:0);
        }
    }

    sealed class SettingsWindow:Form
    {
        [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr hwnd,int attr,ref int value,int size);
        protected override void OnHandleCreated(EventArgs e){base.OnHandleCreated(e);try{int yes=1;if(DwmSetWindowAttribute(Handle,20,ref yes,4)!=0)DwmSetWindowAttribute(Handle,19,ref yes,4);}catch{}}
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
        Panel body,scroll,composer,emptyWelcome;
        FlowLayoutPanel stack;
        TextBox input;
        Label status,tip,placeholder;
        Button send,stop,settings,newChat,deleteChat;
        CancellationTokenSource pending;
        bool busy,changingSidebar,emptyMode=true,resizing;
        string connectionStatus;
                const int WmDwmDarkMode=20;
        [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr hwnd,int attr,ref int value,int size);
        protected override void OnHandleCreated(EventArgs e){
            base.OnHandleCreated(e);try{int yes=1;if(DwmSetWindowAttribute(Handle,WmDwmDarkMode,ref yes,4)!=0)DwmSetWindowAttribute(Handle,19,ref yes,4);}catch{}
        }
        public ChatWindow(){
            Text="Cerebra AI · Synthesis Lumina";StartPosition=FormStartPosition.CenterScreen;Size=new Size(1110,760);MinimumSize=new Size(720,520);AutoScaleMode=AutoScaleMode.Dpi;BackColor=Ui.Bg;ForeColor=Ui.Ink;Font=Ui.Font(10);
            try{chats=Storage.LoadChats();}catch{chats=new List<Conversation>();}
            if(chats.Count==0)chats.Add(new Conversation());current=chats[0];
            connectionStatus=Storage.Configured?"Настроено · готово к запросу":"Нет подключения · открой настройки";
            var layout=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=2,RowCount=1,BackColor=Ui.Bg};
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,229));layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));layout.RowStyles.Add(new RowStyle(SizeType.Percent,100));Controls.Add(layout);
            var left=new TableLayoutPanel{Dock=DockStyle.Fill,RowCount=6,ColumnCount=1,Padding=new Padding(13,10,13,10),BackColor=Ui.Side};
            left.RowStyles.Add(new RowStyle(SizeType.Absolute,53));left.RowStyles.Add(new RowStyle(SizeType.Absolute,42));left.RowStyles.Add(new RowStyle(SizeType.Absolute,38));left.RowStyles.Add(new RowStyle(SizeType.Percent,100));left.RowStyles.Add(new RowStyle(SizeType.Absolute,34));left.RowStyles.Add(new RowStyle(SizeType.Absolute,43));layout.Controls.Add(left,0,0);
            var brand=new Panel{Dock=DockStyle.Fill,BackColor=Ui.Side};
            var mark=new LogoMark();mark.SetBounds(2,8,35,35);brand.Controls.Add(mark);var brandLabel=Ui.Label("CEREBRA",15,true);brandLabel.SetBounds(45,5,148,27);brand.Controls.Add(brandLabel);var subbrand=Ui.Label("STUDIO AI",8,false,Ui.Mint);subbrand.SetBounds(46,27,135,17);brand.Controls.Add(subbrand);left.Controls.Add(brand,0,0);
            newChat=new ModernButton("＋   Новый чат",false){Quiet=true,AlignLeft=true,Font=Ui.Font(11,true),Radius=10};newChat.Dock=DockStyle.Fill;newChat.Margin=new Padding(0,0,0,2);newChat.Click+=delegate{CreateChat();};left.Controls.Add(newChat,0,1);
            var listHeading=Ui.Label("История",10,true,Ui.Muted);listHeading.Padding=new Padding(11,0,0,0);listHeading.Dock=DockStyle.Fill;left.Controls.Add(listHeading,0,2);
            sidebar=new ListBox{Dock=DockStyle.Fill,BackColor=Ui.Side,ForeColor=Ui.Ink,BorderStyle=BorderStyle.None,Font=Ui.Font(10),IntegralHeight=false,DrawMode=DrawMode.OwnerDrawFixed,ItemHeight=38};
            sidebar.DrawItem+=DrawChat;
            sidebar.SelectedIndexChanged+=delegate{if(!changingSidebar&&!busy&&sidebar.SelectedItem is Conversation){current=(Conversation)sidebar.SelectedItem;Render(null);input.Clear();UpdateState();}};
            left.Controls.Add(sidebar,0,3);
            deleteChat=new ModernButton("Удалить текущий чат",false){Quiet=true,AlignLeft=true,Font=Ui.Font(9),ForeColor=Ui.Muted,Radius=9};deleteChat.Dock=DockStyle.Fill;
            deleteChat.Click+=delegate{if(busy)return;if(MessageBox.Show(this,"Удалить текущий локальный диалог?","Удалить чат",MessageBoxButtons.YesNo)!=DialogResult.Yes)return;
                chats.Remove(current);if(chats.Count==0)chats.Add(new Conversation());current=chats[0];Save();RefreshSidebar();Render(null);UpdateState();};left.Controls.Add(deleteChat,0,4);
            settings=new ModernButton("⚙   Подключение сервера",false){Quiet=true,AlignLeft=true,Font=Ui.Font(10),Radius=9};settings.Dock=DockStyle.Fill;settings.Click+=delegate{OpenSettings();};left.Controls.Add(settings,0,5);
            var right=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,RowCount=2,BackColor=Ui.Bg};
            right.RowStyles.Add(new RowStyle(SizeType.Absolute,67));right.RowStyles.Add(new RowStyle(SizeType.Percent,100));layout.Controls.Add(right,1,0);
            var header=new Panel{Dock=DockStyle.Fill,BackColor=Ui.Bg,Padding=new Padding(26,9,26,2)};
            var title=Ui.Label("Synthesis Lumina",16,true);title.SetBounds(26,8,320,31);header.Controls.Add(title);
            tip=Ui.Label("Экспериментальная модель · онлайн",9,false,Ui.Muted);tip.SetBounds(27,39,650,21);tip.Anchor=AnchorStyles.Left|AnchorStyles.Right|AnchorStyles.Top;header.Controls.Add(tip);right.Controls.Add(header,0,0);
            body=new Panel{Dock=DockStyle.Fill,BackColor=Ui.Bg};right.Controls.Add(body,0,1);
            scroll=new Panel{BackColor=Ui.Bg,AutoScroll=true,TabStop=false};body.Controls.Add(scroll);
            stack=new FlowLayoutPanel{BackColor=Ui.Bg,FlowDirection=FlowDirection.TopDown,WrapContents=false,AutoSize=true,AutoSizeMode=AutoSizeMode.GrowAndShrink,Location=new Point(4,4),Margin=new Padding(0),Padding=new Padding(0)};scroll.Controls.Add(stack);
            emptyWelcome=new Panel{BackColor=Ui.Bg};body.Controls.Add(emptyWelcome);
            var bigMark=new LogoMark();bigMark.SetBounds(0,0,58,58);emptyWelcome.Controls.Add(bigMark);
            var welcome=Ui.Label("Чем могу помочь?",25,true);welcome.TextAlign=ContentAlignment.MiddleCenter;emptyWelcome.Controls.Add(welcome);
            var intro=Ui.Label("Собственная модель Cerebra. Давай поговорим.",11,false,Ui.Muted);intro.TextAlign=ContentAlignment.MiddleCenter;emptyWelcome.Controls.Add(intro);
            emptyWelcome.Resize+=delegate{bigMark.Left=(emptyWelcome.Width-bigMark.Width)/2;welcome.SetBounds(0,65,emptyWelcome.Width,50);intro.SetBounds(0,116,emptyWelcome.Width,30);};
            composer=new RoundedPanel{BackColor=Ui.Card,Radius=24,Outline=Ui.Border};body.Controls.Add(composer);
            input=new TextBox{Multiline=true,MaxLength=400,Font=Ui.Font(12),BackColor=Ui.Card,ForeColor=Ui.Ink,BorderStyle=BorderStyle.None,ScrollBars=ScrollBars.Vertical,AcceptsReturn=true};
            input.AccessibleName="Вопрос для Lumina";composer.Controls.Add(input);
            placeholder=Ui.Label("Спроси Lumina…",12,false,Ui.Muted);placeholder.BackColor=Ui.Card;placeholder.Cursor=Cursors.IBeam;placeholder.Click+=delegate{input.Focus();};composer.Controls.Add(placeholder);
            input.TextChanged+=delegate{placeholder.Visible=input.TextLength==0&&!input.Focused;};input.GotFocus+=delegate{placeholder.Visible=false;};input.LostFocus+=delegate{placeholder.Visible=input.TextLength==0;};
            input.KeyDown+=(s,e)=>{if(e.KeyCode==Keys.Enter&&(e.Control||!e.Shift)){e.SuppressKeyPress=true;e.Handled=true;SendQuestion();}};
            send=new ModernButton("↑",true){Font=Ui.Font(17,true),Radius=20};send.AccessibleName="Отправить";send.Click+=delegate{SendQuestion();};composer.Controls.Add(send);
            stop=new ModernButton("■",false){Font=Ui.Font(12,true),Radius=20};stop.AccessibleName="Остановить запрос";stop.Click+=delegate{if(pending!=null){pending.Cancel();status.Text="Останавливаю запрос…";}};composer.Controls.Add(stop);
            composer.Resize+=delegate{input.SetBounds(17,15,Math.Max(40,composer.Width-86),Math.Max(32,composer.Height-26));placeholder.SetBounds(18,15,Math.Max(40,composer.Width-86),31);send.SetBounds(composer.Width-53,composer.Height-51,40,40);stop.Bounds=send.Bounds;};
            status=Ui.Label("",9,false,Ui.Muted);status.TextAlign=ContentAlignment.MiddleCenter;body.Controls.Add(status);
            body.Resize+=delegate{LayoutBody();};scroll.Resize+=delegate{ResizeRows();};
            RefreshSidebar();Render(null);UpdateState();Shown+=delegate{LayoutBody();};
            FormClosing+=delegate{if(pending!=null)pending.Cancel();};
        }
        void DrawChat(object sender,DrawItemEventArgs e){
            if(e.Index<0||e.Index>=sidebar.Items.Count)return;var g=e.Graphics;g.SmoothingMode=SmoothingMode.AntiAlias;using(var background=new SolidBrush(Ui.Side))g.FillRectangle(background,e.Bounds);
            bool selected=(e.State&DrawItemState.Selected)!=0;
            if(selected){using(var p=Ui.Round(new Rectangle(e.Bounds.X+1,e.Bounds.Y+3,e.Bounds.Width-3,e.Bounds.Height-6),10))using(var b=new SolidBrush(Ui.Card)){g.FillPath(b,p);}
                using(var b=new SolidBrush(Ui.Mint))g.FillRectangle(b,e.Bounds.X+5,e.Bounds.Y+11,3,e.Bounds.Height-22);}
            TextRenderer.DrawText(g,sidebar.Items[e.Index].ToString(),Ui.Font(10),new Rectangle(e.Bounds.X+14,e.Bounds.Y,e.Bounds.Width-23,e.Bounds.Height),selected?Ui.Ink:Ui.Muted,TextFormatFlags.VerticalCenter|TextFormatFlags.EndEllipsis|TextFormatFlags.SingleLine|TextFormatFlags.NoPrefix);
        }
        void LayoutBody(){
            if(body==null||body.Width<10||body.Height<10)return;
            int width=Math.Max(120,Math.Min(800,body.ClientSize.Width-56));
            int x=(body.ClientSize.Width-width)/2;
            int composerHeight=emptyMode?82:82;
            int composerY=emptyMode?Math.Min(body.ClientSize.Height-112,Math.Max(158,(body.ClientSize.Height-146)/2+62)):Math.Max(0,body.ClientSize.Height-112);
            composer.SetBounds(x,composerY,width,composerHeight);composer.BringToFront();
            status.SetBounds(x,composerY+composerHeight+6,width,23);status.BringToFront();
            emptyWelcome.SetBounds(x,Math.Max(0,composerY-164),width,150);emptyWelcome.Visible=emptyMode;
            scroll.SetBounds(x,0,width,Math.Max(0,composerY-13));scroll.Visible=!emptyMode;ResizeRows();
        }
        void ResizeRows(){
            if(resizing||scroll==null||stack==null||scroll.ClientSize.Width<30)return;
            resizing=true;try{
                int width=Math.Max(100,scroll.ClientSize.Width-SystemInformation.VerticalScrollBarWidth-12);
                stack.SuspendLayout();foreach(Control c in stack.Controls){var row=c as MessageRow;if(row!=null)row.SetWidth(width);}stack.ResumeLayout(true);
            }finally{resizing=false;}
        }
        void CopyAnswer(string answer){try{Clipboard.SetText(answer);status.Text="Ответ скопирован.";}catch{status.Text="Не удалось скопировать.";} }
        void AddRow(string text,bool user,bool waiting=false){
            var row=new MessageRow(text,user,waiting);row.CopyRequested+=CopyAnswer;
            row.SetWidth(Math.Max(100,scroll.ClientSize.Width-SystemInformation.VerticalScrollBarWidth-12));stack.Controls.Add(row);
        }
        void Save(){try{Storage.SaveChats(chats);}catch{status.Text="Не удалось сохранить историю на диске.";}}
        void RefreshSidebar(){changingSidebar=true;sidebar.Items.Clear();foreach(var c in chats)sidebar.Items.Add(c);sidebar.SelectedItem=current;changingSidebar=false;}
        void CreateChat(){if(busy)return;if(current.Turns.Count==0){input.Clear();input.Focus();return;}if(chats.Count>=100){status.Text="Удалите один из старых диалогов.";return;}current=new Conversation();chats.Insert(0,current);Save();RefreshSidebar();Render(null);input.Clear();UpdateState();input.Focus();}
        void OpenSettings(){if(busy)return;using(var d=new SettingsWindow()){if(d.ShowDialog(this)==DialogResult.OK){connectionStatus=Storage.Configured?"Настройка сохранена · готово к запросу":"Нет подключения · открой настройки";tip.Text="Экспериментальная модель · онлайн";UpdateState();input.Focus();}}}
        void UpdateState(){
            send.Enabled=!busy;send.Visible=!busy;stop.Enabled=busy;stop.Visible=busy;settings.Enabled=!busy;newChat.Enabled=!busy;deleteChat.Enabled=!busy;sidebar.Enabled=!busy;input.ReadOnly=busy;
            status.Text=busy?"Ожидаю ответ собственной Lumina…":connectionStatus;
        }
        void Render(string outgoing){
            emptyMode=current.Turns.Count==0&&outgoing==null;
            stack.SuspendLayout();while(stack.Controls.Count>0)stack.Controls[0].Dispose();
            if(!emptyMode){
                foreach(Turn t in current.Turns){AddRow(t.Question,true);AddRow(t.Answer,false);}
                if(outgoing!=null){AddRow(outgoing,true);AddRow("Генерация…",false,true);}
            }
            stack.ResumeLayout(true);LayoutBody();
            if(!emptyMode&&stack.Controls.Count>0){scroll.ScrollControlIntoView(stack.Controls[stack.Controls.Count-1]);}
        }
        async void SendQuestion(){
            string q=input.Text.Trim();if(busy||q.Length==0)return;
            if(!Storage.Configured){OpenSettings();return;}
            Credential c;try{c=Storage.LoadCredentials();}catch{status.Text="Не удалось прочитать подключение. Введи ключ снова.";OpenSettings();return;}
            if(q.Contains(c.Token)){status.Text="Ключ доступа нельзя отправлять в чат.";return;}
            var previous=current.Turns.ToList();busy=true;pending=new CancellationTokenSource(TimeSpan.FromSeconds(110));input.Clear();UpdateState();Render(q);
            string failure=null;
            try{
                ModelReply reply=await OwnClient.Ask(c,q,previous,pending.Token);
                if(IsDisposed)return;
                if(current.Turns.Count>=100)current.Turns.RemoveAt(0);
                current.Turns.Add(new Turn{Question=q,Answer=reply.Text,ConnectionId=c.ConnectionId,Revision=reply.Revision});
                if(current.Title=="Новый чат"){current.Title=q.Replace("\n"," ").Replace("\r"," ");if(current.Title.Length>36)current.Title=current.Title.Substring(0,36)+"…";}
                RefreshSidebar();Save();
                tip.Text="Экспериментальная модель · checkpoint "+reply.Revision.Substring(0,12)+(reply.Finish=="length"?" · лимит длины":"");
                connectionStatus="Подключено · ответ получен";
            }catch(FriendlyException e){failure=e.Message;}
             catch(OperationCanceledException){failure="Ожидание остановлено или истекло. Запрос автоматически не повторяется.";}
             catch{failure="Не удалось получить ответ Lumina.";}
            finally{
                if(pending!=null){pending.Dispose();pending=null;}busy=false;
                if(!IsDisposed){if(failure!=null)input.Text=q;Render(null);UpdateState();if(failure!=null){connectionStatus=failure;status.Text=failure;}input.Focus();}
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
