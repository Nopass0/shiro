// A separate, offline Win32 application. No link, messages or state shared
// with Shiro. It receives native mouse events like any other foreground app.
// Build: clang -municode -mwindows -O2 inbox.c -lgdi32 -o inbox.exe
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <stdio.h>
#include <wchar.h>

#define W 860
#define H 832
#define BG RGB(243,246,251)
#define PANEL RGB(255,255,255)
#define DARK RGB(25,38,66)
#define BLUE RGB(51,80,201)
#define MUTE RGB(81,98,131)
#define MINT RGB(6,117,99)
#define SKY RGB(227,235,255)
#define GREEN RGB(216,245,236)
#define LINE RGB(213,223,237)
#define RED RGB(183,64,48)
static int stage, clicks, errors, variant, mode, drift, last, choice, closed;
static HWND root, widgets[56], status_text;
static HFONT head, norm, small, bold;
static POINT at;
static DWORD click_tick;
static const wchar_t *from[]={L"Татьяна Соколова", L"Борис Ильин",L"Михаил Волков",L"Анна Белова",L"Олег Рыбаков"};
static const wchar_t *subj[]={L"Поездка на выходные",L"Отчёт за ноябрь",L"Смета проекта",L"Расписание встреч",L"Книга на полке"};
static const wchar_t *date[]={L"12 дек",L"08 дек",L"19 дек",L"21 дек",L"10 дек"};
static const int order[4][5]={{0,1,2,3,4},{3,2,0,4,1},{3,1,2,4,0},{1,2,0,3,4}};
static const wchar_t *names[4]={L"Сортировка не выбрана",L"Сортировка по дате",L"Сортировка по отправителю",L"Сортировка сначала непрочитанные"};
static const wchar_t *last_name=L"Ожидание";
static void box(HDC dc,int x,int y,int w,int h,COLORREF c,int radius){
    HBRUSH b=CreateSolidBrush(c);
    HGDIOBJ old=SelectObject(dc,b), pen=SelectObject(dc,GetStockObject(NULL_PEN));
    RoundRect(dc,x,y,x+w+1,y+h+1,radius,radius);
    SelectObject(dc,pen);SelectObject(dc,old);DeleteObject(b);
}
static void write_at(HDC dc,int x,int y,const wchar_t *s,HFONT font,COLORREF c){
    SetBkMode(dc,TRANSPARENT);SetTextColor(dc,c);SelectObject(dc,font);
    TextOutW(dc,x,y,s,lstrlenW(s));
}
static HFONT face(int h,int weight){
    return CreateFontW(-h,0,0,0,weight,0,0,0,DEFAULT_CHARSET,OUT_TT_PRECIS,CLIP_DEFAULT_PRECIS,CLEARTYPE_QUALITY,DEFAULT_PITCH,L"Tahoma");
}
static void draw(HDC dc){
    box(dc,0,0,W,H,BG,0);
    box(dc,0,0,W,94,DARK,0);
    write_at(dc,28,20,L"Лаборатория  /  Почта",head,RGB(250,252,255));
    write_at(dc,29,59,L"Автономный тест Win32     •     Все письма вымышлены",small,RGB(189,207,236));
    wchar_t buf[160];
    wsprintfW(buf,L"Шаг   %d / 3",stage);
    write_at(dc,W-158,28,buf,bold,RGB(124,237,204));
    for(int i=0;i<3;++i)box(dc,W-159+i*43,58,37,4,stage>i?RGB(112,222,193):RGB(77,96,132),4);
    box(dc,20,113,820,164,PANEL,22);
    write_at(dc,38,128,L"Папки и инструменты",bold,DARK);
    write_at(dc,615,132,drift?L"Раскладка изменилась":L"Живые кнопки Windows",small,drift?RED:MUTE);
    box(dc,20,292,820,329,PANEL,20);
    write_at(dc,38,310,stage?L"Входящие   /   5 писем":L"Обзор   /   5 писем",bold,DARK);
    write_at(dc,38,352,L"ОТ  КОГО",small,MUTE);
    write_at(dc,317,352,L"ТЕМА",small,MUTE);
    write_at(dc,713,352,L"ДАТА",small,MUTE);
    for(int i=0;i<5;++i){
        int j=order[choice][i],y=381+i*45;
        if(i%2==0)box(dc,32,y,792,43,choice?GREEN:BG,8);
        if(j==1||j==2)box(dc,45,y+18,8,8,BLUE,8);
        write_at(dc,67,y+10,from[j],norm,DARK);
        write_at(dc,316,y+10,subj[j],norm,DARK);
        write_at(dc,712,y+10,date[j],norm,choice?MINT:MUTE);
    }
    box(dc,20,636,820,176,PANEL,22);
    write_at(dc,38,652,L"События мыши",bold,DARK);
    wsprintfW(buf,L"Нажатий   %d       Ошибок   %d",clicks,errors);
    write_at(dc,551,656,buf,norm,errors?RED:MINT);
    box(dc,38,692,784,51,choice?GREEN:SKY,12);
    if(clicks)wsprintfW(buf,L"%02d    %s     ·     X %d    Y %d",clicks,last_name,at.x,at.y);
    else lstrcpyW(buf,L"Кликов пока нет");
    write_at(dc,56,705,buf,bold,choice?MINT:BLUE);
    write_at(dc,40,761,choice?L"Готово. Порядок писем проверяется по окну.":L"F6   Переставить кнопки      F7   Начать заново      F9   Остановить Shiro",small,MUTE);
}
static void make(int id,const wchar_t *name,int x,int y,int w,int h,int active){
    widgets[id]=CreateWindowW(L"BUTTON",name,WS_CHILD|WS_VISIBLE|BS_OWNERDRAW|WS_TABSTOP,
        x,y,w,h,root,(HMENU)(INT_PTR)id,0,0);
    SendMessageW(widgets[id],WM_SETFONT,(WPARAM)norm,TRUE);
    if(!active)EnableWindow(widgets[id],FALSE);
}
static void reset(){
    for(int i=0;i<56;++i)if(widgets[i]){DestroyWindow(widgets[i]);widgets[i]=NULL;}
    if(status_text)DestroyWindow(status_text);
    int a[8]={0,1,2,3,4,5,6,7};
    int seed=(variant+stage*107+drift*47+1)*37;
    for(int i=7;i>0;--i){seed=(seed*23+293)%65521;int k=seed%(i+1);int tmp=a[k];a[k]=a[i];a[i]=tmp;}
    const wchar_t *labels[8]={L"Архив",L"Отправленные",L"Черновики",L"Помеченные",L"Поиск писем",L"Свойства",L"Категории",L"Обновить"};
    int ids[8]={10,11,12,13,14,15,16,17};
    if(stage==0){labels[2]=L"Входящие";ids[2]=1;labels[5]=L"Входящие за год";}
    if(stage==1){labels[3]=L"Сортировка";ids[3]=2;labels[5]=L"Сортировка папок";}
    if(stage==2){
        labels[0]=L"По дате";labels[1]=L"По отправителю";labels[2]=L"Сначала непрочитанные";
        labels[3]=L"По дате изменения";labels[5]=L"По теме";labels[6]=L"По размеру";
        ids[0]=3;ids[1]=4;ids[2]=5;
    }
    if(stage==3){labels[2]=L"Входящие";labels[4]=L"Сортировка";}
    int i=0;
    for(;i<8;i++){
        int pos=a[i];if(drift)pos=(pos+3)%8;
        make(ids[i],labels[i],37+(pos%4)*197,166+(pos/4)*51,188,42,i!=7);
    }
    status_text=CreateWindowW(L"STATIC",names[choice],WS_CHILD|WS_VISIBLE|SS_RIGHT,450,314,360,28,root,(HMENU)50,0,0);
    SendMessageW(status_text,WM_SETFONT,(WPARAM)norm,TRUE);
    InvalidateRect(root,NULL,TRUE);
}
static LRESULT CALLBACK window(HWND h,UINT msg,WPARAM wp,LPARAM lp){
    switch(msg){
    case WM_ERASEBKGND:return 1;
    case WM_PAINT:{
        PAINTSTRUCT ps; HDC dc=BeginPaint(h,&ps);
        HDC mem=CreateCompatibleDC(dc);HBITMAP bitmap=CreateCompatibleBitmap(dc,W,H);
        HGDIOBJ prev=SelectObject(mem,bitmap);
        draw(mem);BitBlt(dc,0,0,W,H,mem,0,0,SRCCOPY);
        SelectObject(mem,prev);DeleteObject(bitmap);DeleteDC(mem);EndPaint(h,&ps);return 0;
    }
    case WM_CTLCOLORSTATIC:SetTextColor((HDC)wp,choice?MINT:MUTE);SetBkColor((HDC)wp,PANEL);return (LRESULT)GetStockObject(WHITE_BRUSH);
    case WM_DRAWITEM:{
        DRAWITEMSTRUCT *x=(DRAWITEMSTRUCT*)lp;wchar_t text[120];GetWindowTextW(x->hwndItem,text,120);
        int selected=(x->itemState&ODS_SELECTED)!=0;
        box(x->hDC,0,0,188,42,selected?BLUE:SKY,10);SetBkMode(x->hDC,TRANSPARENT);
        SelectObject(x->hDC,lstrlenW(text)>18?small:norm);
        SetTextColor(x->hDC,(x->itemState&ODS_DISABLED)?RGB(149,159,188):(selected?PANEL:DARK));
        DrawTextW(x->hDC,text,-1,&x->rcItem,DT_CENTER|DT_VCENTER|DT_SINGLELINE);return TRUE;
    }
    case WM_COMMAND:{
        int id=LOWORD(wp);if(HIWORD(wp)!=BN_CLICKED||!lp||id>50||widgets[id]!=(HWND)lp)return 0;
        clicks++;last=id;GetCursorPos(&at);ScreenToClient(h,&at);click_tick=GetTickCount();
        static wchar_t label[128];GetWindowTextW((HWND)lp,label,128);last_name=label;
        if((stage==0&&id==1)||(stage==1&&id==2)||(stage==2&&id>=3&&id<=5)){
            if(stage==2)choice=id-2;stage++;
        }else errors++;
        printf("{\"clicked\":%d,\"x\":%ld,\"y\":%ld,\"stage\":%d,\"errors\":%d,\"choice\":%d,\"variant\":%d,\"tick\":%lu}\n",id,at.x,at.y,stage,errors,choice,variant,click_tick);fflush(stdout);
        PostMessageW(h,WM_APP,0,0);return 0;
    }
    case WM_APP:reset();return 0;
    case WM_DESTROY:PostQuitMessage(0);return 0;
    }
    return DefWindowProcW(h,msg,wp,lp);
}
int wmain(int argc,wchar_t **argv){
    SetProcessDPIAware();
    if(argc>1)variant=_wtoi(argv[1])%10000;
    norm=face(17,400);small=face(15,400);head=face(26,700);bold=face(20,700);
    WNDCLASSW wc={0};wc.lpfnWndProc=window;wc.hInstance=GetModuleHandleW(NULL);wc.hCursor=LoadCursorW(NULL,IDC_ARROW);wc.lpszClassName=L"OfflineInbox";
    RegisterClassW(&wc);
    root=CreateWindowW(wc.lpszClassName,L"Почта · Учебное окно",WS_OVERLAPPED|WS_CAPTION|WS_SYSMENU|WS_MINIMIZEBOX|WS_CLIPCHILDREN,916,0,W+8,H+34,NULL,NULL,wc.hInstance,NULL);
    if(!root)return 1;
    reset();ShowWindow(root,SW_SHOW);UpdateWindow(root);MSG m;
    while(GetMessageW(&m,NULL,0,0)>0){
        if(m.message==WM_KEYDOWN&&(m.wParam==VK_F6||m.wParam==VK_F7)){
            if(m.wParam==VK_F6)drift^=1;
            else {stage=clicks=errors=choice=drift=0;variant++;}
            reset();continue;
        }
        TranslateMessage(&m);DispatchMessageW(&m);
    }
    DeleteObject(head);DeleteObject(bold);DeleteObject(norm);DeleteObject(small);
    return 0;
}
